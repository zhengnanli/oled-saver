# oled-saver

A screen saver for one OLED panel on Hyprland. It shows sound propagating
through a deep-ocean sound channel, and it starts only when the panel's
picture has stopped changing. Other monitors are not touched, so you can keep
working on them.

![Rays in the Munk sound-speed profile](docs/screenshot.png)

## What it shows

A source sends acoustic rays into a 5 km deep, 100 km long ocean with the
Munk sound-speed profile (channel axis at 1300 m). Blue rays stay in the
sound channel. Violet rays hit the surface or the bottom. Pulses travel
along the rays at their acoustic travel time, so together they draw the
time front. The source depth and the launch fan drift slowly, so no pixel
stays lit. After 10 minutes the overlay turns black (OLED pixels off).

## How it works

- `oled-saver-daemon` (Python, no dependencies besides `grim` and `hyprctl`)
  grabs a 1/8-scale thumbnail of the output at 10 s intervals. When the picture has
  not changed for 3 minutes and you are not using that output, it starts the
  overlay. The overlay closes when you move the cursor onto the output, or
  type while it has focus.
- `oled-saver` (Rust, wgpu) is a layer-shell overlay on that output. The CPU
  traces 25 rays at 0.5 s intervals and resamples each ray on a fixed range
  grid. The vertex shader interpolates between the two most recent traces,
  so the rays move smoothly as the source depth changes. The pulses are
  computed in the fragment shader. It renders at the panel's native resolution through
  `wp_viewporter`, so fractional scales stay sharp. It does not take
  keyboard focus, and it hides the cursor while the cursor is over it.

Black is used instead of DPMS off because Hyprland's
`misc:mouse_move_enables_dpms` turns the panel back on at each mouse move
on another monitor.

## Install

```sh
cargo build --release
install -m755 target/release/oled-saver oled-saver-daemon ~/.local/bin/
```

The daemon reads the idle state from a flag file that hypridle maintains.
Add this listener to `~/.config/hypr/hypridle.conf`:

```
listener {
    timeout = 60
    on-timeout = touch "$XDG_RUNTIME_DIR/oled-saver.idle"
    on-resume = rm -f "$XDG_RUNTIME_DIR/oled-saver.idle"
}
```

Start the daemon with Hyprland (Lua config shown; the output defaults to
`eDP-1`):

```lua
hl.exec_cmd("~/.local/bin/oled-saver-daemon eDP-1")
```

Run `oled-saver eDP-1` alone to preview the animation; stop it with Ctrl+C.

## Tuning

The thresholds are constants at the top of `oled-saver-daemon` (`STATIC_S`,
`GRAB_S`, `CHANGED_FRAC`) and of `src/main.rs` (`BLACK_S`, ocean size, ray
count, pulse speed).
