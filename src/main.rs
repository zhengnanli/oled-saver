//! Full-screen overlay for one output: acoustic rays from a source in a
//! deep-water sound channel (Munk sound-speed profile), with pulses that
//! travel along the rays at their travel time. The source depth and the
//! launch fan drift, so no pixel stays lit. After BLACK_S seconds the
//! overlay turns black and stops drawing.
//!
//!     oled-saver [OUTPUT]     (default eDP-1; exits on SIGTERM)

use std::{
    ptr::NonNull,
    time::{Duration, Instant},
};

use raw_window_handle::{RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState},
    delegate_compositor, delegate_layer, delegate_output, delegate_pointer, delegate_registry,
    delegate_seat, delegate_simple,
    output::{OutputHandler, OutputState},
    registry::{ProvidesRegistryState, RegistryState, SimpleGlobal},
    registry_handlers,
    reexports::{
        calloop::EventLoop,
        calloop_wayland_source::WaylandSource,
    },
    seat::{
        Capability, SeatHandler, SeatState,
        pointer::{PointerEvent, PointerEventKind, PointerHandler},
    },
    shell::{
        WaylandSurface,
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
    },
};
use wayland_client::{
    Connection, Dispatch, Proxy, QueueHandle,
    globals::registry_queue_init,
    protocol::{wl_output, wl_pointer, wl_seat, wl_surface},
};
use wayland_protocols::wp::viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter};

const BLACK_S: f32 = 600.0; // animation length [s]
const FRAME: Duration = Duration::from_millis(33); // about 30 frames/s

// Ocean and display
const DEPTH: f32 = 5000.0; // [m]
const RANGE: f32 = 100e3; // [m]
const DS: f32 = 200.0; // ray arc step [m]
const NRAYS: usize = 25;
const SPEEDUP: f32 = 3.5; // acoustic seconds per screen second
const GAP: f32 = 22.0; // acoustic seconds between pulses
const TAIL: f32 = 1.2; // pulse tail [acoustic s]
const RETRACE_S: f32 = 0.5; // ray update period [s]
const MARGIN: f32 = 0.04; // top and bottom margin, fraction of height

fn c_munk(z: f32) -> f32 {
    let eta = 2.0 * (z - 1300.0) / 1300.0;
    1500.0 * (1.0 + 0.00737 * (eta + (-eta).exp() - 1.0))
}

fn dc_dz(z: f32) -> f32 {
    let eta = 2.0 * (z - 1300.0) / 1300.0;
    1500.0 * 0.00737 * (1.0 - (-eta).exp()) * 2.0 / 1300.0
}

/// Trace one ray. Returns (range, depth, travel time) points and whether the
/// ray hit the surface or the bottom.
fn trace(zs: f32, theta: f32) -> (Vec<[f32; 3]>, bool) {
    let c0 = c_munk(zs);
    let xi = theta.cos() / c0; // ray parameter, constant in a layered ocean
    let mut zeta = theta.sin() / c0;
    let (mut r, mut z, mut tau, mut hit) = (0.0f32, zs, 0.0f32, false);
    let mut pts = vec![[r, z, tau]];
    while r < RANGE && pts.len() < 1500 {
        let c = c_munk(z);
        r += DS * c * xi;
        z += DS * c * zeta;
        zeta -= DS * dc_dz(z) / (c * c);
        tau += DS / c;
        if z < 0.0 {
            (z, zeta, hit) = (-z, -zeta, true);
        } else if z > DEPTH {
            (z, zeta, hit) = (2.0 * DEPTH - z, -zeta, true);
        }
        pts.push([r, z, tau]);
    }
    (pts, hit)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    pos: [f32; 2],
    uv: [f32; 2],
    tau: f32,
    kind: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [f32; 2],
    now: f32,
    gap: f32,
    tail: f32,
    half_width: f32,
    source: [f32; 2],
    source_glow: f32,
    fade: f32,
    _pad: [f32; 2],
}

/// Source depth [m] and launch half-angle [rad] at screen time t [s].
fn geometry(t: f32) -> (f32, f32) {
    use std::f32::consts::TAU;
    let zs = 1300.0 + 800.0 * (TAU * t / 97.0).sin();
    let half = (15.0 + 6.0 * (TAU * t / 61.0).sin()).to_radians();
    (zs, half)
}

/// Ribbon triangles for the rays, in framebuffer pixels.
fn build_rays(t: f32, w: f32, h: f32, hw: f32) -> Vec<Vertex> {
    let (zs, half) = geometry(t);
    let m = MARGIN * h;
    let (sx, sy) = (w / RANGE, (h - 2.0 * m) / DEPTH);
    let mut v = Vec::new();
    for k in 0..NRAYS {
        let theta = -half + 2.0 * half * k as f32 / (NRAYS - 1) as f32;
        let (pts, hit) = trace(zs, theta);
        let kind = if hit { 0.0 } else { 1.0 };
        let xy: Vec<[f32; 2]> = pts.iter().map(|p| [p[0] * sx, m + p[1] * sy]).collect();
        // normal at each point from its neighbours
        let normal = |i: usize| {
            let a = xy[i.saturating_sub(1)];
            let b = xy[(i + 1).min(xy.len() - 1)];
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l = (dx * dx + dy * dy).sqrt().max(1e-6);
            [-dy / l * hw, dx / l * hw]
        };
        for i in 0..xy.len() - 1 {
            let (n0, n1) = (normal(i), normal(i + 1));
            let (p0, p1) = (xy[i], xy[i + 1]);
            let (t0, t1) = (pts[i][2], pts[i + 1][2]);
            let vert = |p: [f32; 2], n: [f32; 2], s: f32, tau: f32| Vertex {
                pos: [p[0] + s * n[0], p[1] + s * n[1]],
                uv: [s, 0.0],
                tau,
                kind,
            };
            let a = vert(p0, n0, -1.0, t0);
            let b = vert(p0, n0, 1.0, t0);
            let c = vert(p1, n1, -1.0, t1);
            let d = vert(p1, n1, 1.0, t1);
            v.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    // source dot: a quad placed by the vertex shader
    for uv in [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
        v.push(Vertex { pos: [0.0, 0.0], uv, tau: 0.0, kind: 2.0 });
    }
    v
}

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    alpha: wgpu::CompositeAlphaMode,
    pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    bind: wgpu::BindGroup,
    vbuf: Option<(wgpu::Buffer, u32)>,
}

struct App {
    registry: RegistryState,
    seat: SeatState,
    outputs: OutputState,
    viewporter: SimpleGlobal<WpViewporter, 1>,
    layer: Option<LayerSurface>,
    viewport: Option<WpViewport>,
    pointer: Option<wl_pointer::WlPointer>,
    gpu: Option<Gpu>,
    phys: (u32, u32), // framebuffer size [px]
    configured: bool,
    exit: bool,
    start: Instant,
    traced_at: f32,
    black_drawn: bool,
}

impl App {
    fn configure_surface(&mut self) {
        let gpu = self.gpu.as_ref().unwrap();
        gpu.surface.configure(
            &gpu.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: gpu.format,
                color_space: wgpu::SurfaceColorSpace::Auto,
                view_formats: vec![],
                alpha_mode: gpu.alpha,
                width: self.phys.0,
                height: self.phys.1,
                desired_maximum_frame_latency: 2,
                present_mode: wgpu::PresentMode::Fifo,
            },
        );
    }

    fn render(&mut self) {
        let t = self.start.elapsed().as_secs_f32();
        let black = t >= BLACK_S;
        if black && self.black_drawn {
            return;
        }
        let (w, h) = (self.phys.0 as f32, self.phys.1 as f32);
        let hw = 6.0 * h / 1800.0; // ribbon half width [px]
        let gpu = self.gpu.as_mut().unwrap();
        if !black && (gpu.vbuf.is_none() || t - self.traced_at >= RETRACE_S) {
            let verts = build_rays(t, w, h, hw);
            let size = (verts.len() * std::mem::size_of::<Vertex>()) as u64;
            if gpu.vbuf.as_ref().map_or(true, |(b, _)| b.size() < size) {
                let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: size * 3 / 2,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.vbuf = Some((buf, 0));
            }
            let (buf, n) = gpu.vbuf.as_mut().unwrap();
            gpu.queue.write_buffer(buf, 0, bytemuck::cast_slice(&verts));
            *n = verts.len() as u32;
            self.traced_at = t;
        }
        let (zs, _) = geometry(t);
        let now = t * SPEEDUP;
        let params = Params {
            size: [w, h],
            now,
            gap: GAP,
            tail: TAIL,
            half_width: hw,
            source: [6.0 * h / 1125.0, MARGIN * h + zs * (h - 2.0 * MARGIN * h) / DEPTH],
            source_glow: 1.0 - (now % GAP) / GAP,
            fade: if black { 0.0 } else { 1.0 },
            _pad: [0.0; 2],
        };
        gpu.queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));

        let frame = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => {
                self.configure_surface();
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let (false, Some((buf, n))) = (black, &gpu.vbuf) {
                pass.set_pipeline(&gpu.pipeline);
                pass.set_bind_group(0, &gpu.bind, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*n, 0..1);
            }
        }
        gpu.queue.submit(Some(enc.finish()));
        gpu.queue.present(frame);
        self.black_drawn = black;
    }
}

fn init_gpu(conn: &Connection, surface: &wl_surface::WlSurface) -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let display = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
        NonNull::new(conn.backend().display_ptr() as *mut _).unwrap(),
    ));
    let window = RawWindowHandle::Wayland(WaylandWindowHandle::new(
        NonNull::new(surface.id().as_ptr() as *mut _).unwrap(),
    ));
    let surface = unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(display),
                raw_window_handle: window,
            })
            .expect("create surface")
    };
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: Some(&surface),
        ..Default::default()
    }))
    .expect("no GPU adapter");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("no GPU device");

    let caps = surface.get_capabilities(&adapter);
    let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
    let alpha = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        caps.alpha_modes[0]
    };

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let additive = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Float32, 3 => Float32],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState { color: additive, alpha: additive }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    Gpu { surface, device, queue, format, alpha, pipeline, params, bind, vbuf: None }
}

fn main() {
    let target = std::env::args().nth(1).unwrap_or_else(|| "eDP-1".into());
    let conn = Connection::connect_to_env().expect("no Wayland display");
    let (globals, mut queue) = registry_queue_init::<App>(&conn).unwrap();
    let qh = queue.handle();
    let compositor = CompositorState::bind(&globals, &qh).expect("wl_compositor");
    let layer_shell = LayerShell::bind(&globals, &qh).expect("layer shell");

    let mut app = App {
        registry: RegistryState::new(&globals),
        seat: SeatState::new(&globals, &qh),
        outputs: OutputState::new(&globals, &qh),
        viewporter: SimpleGlobal::bind(&globals, &qh).expect("wp_viewporter"),
        layer: None,
        viewport: None,
        pointer: None,
        gpu: None,
        phys: (0, 0),
        configured: false,
        exit: false,
        start: Instant::now(),
        traced_at: -1.0,
        black_drawn: false,
    };
    queue.roundtrip(&mut app).unwrap(); // output names and modes

    let (output, phys) = app
        .outputs
        .outputs()
        .find_map(|o| {
            let info = app.outputs.info(&o)?;
            if info.name.as_deref() != Some(target.as_str()) {
                return None;
            }
            let mode = info.modes.iter().find(|m| m.current)?;
            Some((o, (mode.dimensions.0 as u32, mode.dimensions.1 as u32)))
        })
        .unwrap_or_else(|| {
            eprintln!("oled-saver: output {target} not found");
            std::process::exit(1)
        });
    app.phys = phys;

    let surface = compositor.create_surface(&qh);
    let layer = layer_shell.create_layer_surface(&qh, surface, Layer::Overlay, Some("oled-saver"), Some(&output));
    layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
    layer.set_exclusive_zone(-1);
    layer.set_keyboard_interactivity(KeyboardInteractivity::None);
    layer.set_size(0, 0);
    let viewport = app.viewporter.get().unwrap().get_viewport(layer.wl_surface(), &qh, ());
    layer.commit();
    app.gpu = Some(init_gpu(&conn, layer.wl_surface()));
    app.layer = Some(layer);
    app.viewport = Some(viewport);

    let mut event_loop: EventLoop<App> = EventLoop::try_new().unwrap();
    WaylandSource::new(conn, queue).insert(event_loop.handle()).unwrap();
    while !app.exit {
        let next = Instant::now() + FRAME;
        event_loop.dispatch(FRAME, &mut app).unwrap();
        if app.configured {
            app.render();
        }
        // dispatch returns early on events; keep the frame period
        let wait = next.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            event_loop.dispatch(wait, &mut app).unwrap();
        }
    }
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }

    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &LayerSurface,
        cfg: LayerSurfaceConfigure,
        _: u32,
    ) {
        // Draw at the panel's pixel size; the viewport maps it onto the
        // logical size, so a fractional scale stays sharp.
        let (lw, lh) = cfg.new_size;
        if let Some(vp) = &self.viewport {
            vp.set_destination(lw as i32, lh as i32);
        }
        self.configure_surface();
        self.configured = true;
        self.black_drawn = false;
    }
}

impl PointerHandler for App {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        pointer: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for e in events {
            if let PointerEventKind::Enter { serial } = e.kind {
                pointer.set_cursor(serial, None, 0, 0); // hide a parked cursor
            }
        }
    }
}

impl SeatHandler for App {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
    fn new_capability(&mut self, _: &Connection, qh: &QueueHandle<Self>, seat: wl_seat::WlSeat, cap: Capability) {
        if cap == Capability::Pointer && self.pointer.is_none() {
            self.pointer = self.seat.get_pointer(qh, &seat).ok();
        }
    }
    fn remove_capability(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat, cap: Capability) {
        if cap == Capability::Pointer {
            if let Some(p) = self.pointer.take() {
                p.release();
            }
        }
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl CompositorHandler for App {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: i32) {}
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {}
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState, SeatState];
}

impl AsMut<SimpleGlobal<WpViewporter, 1>> for App {
    fn as_mut(&mut self) -> &mut SimpleGlobal<WpViewporter, 1> {
        &mut self.viewporter
    }
}

impl Dispatch<WpViewport, ()> for App {
    fn event(_: &mut Self, _: &WpViewport, _: <WpViewport as Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

delegate_compositor!(App);
delegate_output!(App);
delegate_seat!(App);
delegate_pointer!(App);
delegate_layer!(App);
delegate_registry!(App);
delegate_simple!(App, WpViewporter, 1);

