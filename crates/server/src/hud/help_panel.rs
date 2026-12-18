//! The help panel of the HUD (`h` hotkey), split out to keep `hud.rs` under the length lint.

use super::*;

/// The help lines: the hotkeys, then the two facts about the charts' range and the speed colours.
pub(super) fn panel(l: &mut Vec<String>, w: usize) {
    l.push(top("├", "┤", w));
    l.push(format!("  {MAG}{BOLD}HELP{RST}"));
    for (k, t) in [
        (
            "d",
            "debug panel — the load-time memory report, the last request, events",
        ),
        (
            "g",
            "the 3×2 history grid — GPU load, VRAM, card power, context, decode, junction temp",
        ),
        ("h", "this help"),
        ("q", "hide / show the HUD (the server keeps running)"),
        ("x", "stop the server (graceful; Ctrl-C too)"),
        (
            "+ - 0",
            "scale the frame to the terminal's width (0 fills it, and resets both zooms)",
        ),
        (
            "< >",
            "time zoom: < fits more history into the charts (each column the loudest of its samples), > stretches the recent history",
        ),
    ] {
        l.push(format!("  {DIM}{k}{RST}  {t}"));
    }
    l.push(format!("  {DIM}a chart's title carries the absolute min–max since the server started; its scale is fixed and its ruler reads the window's span{RST}"));
    l.push(format!("  {DIM}while the HUD is up the server's log goes to /tmp/amd-engine-server-hud.log — the screen never scrolls{RST}"));
    l.push(format!(
        "  {DIM}speed colours: ≥ 300 green · ≥ 150 yellow · below cyan{RST}"
    ));
}
