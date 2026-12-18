// Rays are ribbons of triangles. Each vertex carries its travel time tau, so
// the pulses (the time front) are computed here and cost the CPU nothing.

struct Params {
    size: vec2<f32>,   // framebuffer size [px]
    now: f32,          // acoustic time since start [s]
    gap: f32,          // acoustic time between pulses [s]
    tail: f32,         // pulse tail length [s]
    half_width: f32,   // ribbon half width [px]
    source: vec2<f32>, // source position [px]
    source_glow: f32,  // 0..1, peaks when a pulse leaves the source
    fade: f32,         // 1 while animating, 0 when the saver turns black
};
@group(0) @binding(0) var<uniform> p: Params;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,  // ribbon: (side -1..1, 0); dot: quad coords
    @location(2) tau: f32,       // travel time [s]
    @location(3) kind: f32,      // 0 boundary-hitting ray, 1 trapped ray, 2 source
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tau: f32,
    @location(2) kind: f32,
};

@vertex
fn vs(v: VsIn) -> VsOut {
    var o: VsOut;
    var pos = v.pos;
    if (v.kind > 1.5) {
        pos = p.source + v.uv * (8.0 + 10.0 * p.source_glow);
    }
    let ndc = pos / p.size * 2.0 - 1.0;
    o.clip = vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0);
    o.uv = v.uv;
    o.tau = v.tau;
    o.kind = v.kind;
    return o;
}

@fragment
fn fs(i: VsOut) -> @location(0) vec4<f32> {
    if (i.kind > 1.5) {
        let r = length(i.uv);
        let a = smoothstep(1.0, 0.3, r) * (0.35 + 0.65 * p.source_glow);
        return vec4<f32>(vec3<f32>(1.0, 0.75, 0.3) * a * p.fade, 1.0);
    }
    let d = abs(i.uv.x) * p.half_width;  // distance from the ray [px]
    let trapped = i.kind > 0.5;

    // the ray itself: a thin antialiased line
    let core = clamp(1.6 - d, 0.0, 1.0);
    var col = select(vec3<f32>(0.45, 0.15, 0.65) * 0.12,
                     vec3<f32>(0.10, 0.35, 0.85) * 0.22, trapped) * core;

    // pulses: the newest front is at tau = now, older ones every gap
    var pulse = 0.0;
    for (var k = 0; k < 5; k++) {
        let x = p.now - f32(k) * p.gap - i.tau;  // 0 at the head
        if (x >= 0.0 && x < p.tail) {
            pulse = max(pulse, 1.0 - x / p.tail);
        }
    }
    let glow = exp(-d * d / 6.0) * pulse * pulse * 1.3;
    col += vec3<f32>(0.35, 0.95, 1.0) * glow * select(0.5, 1.0, trapped);
    return vec4<f32>(col * p.fade, 1.0);
}
