//! The six chart specs of the control-center grid, in reading order: GPU load, VRAM and card power
//! over the context window's fill, the decode rate and the junction temperature. Fixed scales with
//! grid lines; the `Hist` min–max feeds the titles.

use super::charts::{Chart, GRID_C, GRID_PCT, GRID_TOK, GRID_VRAM, GRID_WATT};
use super::{CYAN, DIM, GRN, Hist, MAG, RED, RST, YLW, rate_color};

/// The six charts of the grid, in reading order: GPU load, VRAM and card power over the context
/// window's fill, the decode rate and the junction temperature. Fixed scales with grid lines;
/// `Hist` keeps the absolute min–max for the title.
pub(super) fn specs<'a>(
    busy: &'a Hist,
    vram: &'a Hist,
    power: &'a Hist,
    ctx: &'a Hist,
    decode: &'a Hist,
    temp: &'a Hist,
    live: f64,
) -> Vec<Chart<'a>> {
    let mut v = Vec::new();
    if !busy.vals.is_empty() {
        v.push(Chart {
            id: "load",
            title: format!(
                "{DIM}GPU LOAD{RST}   now {:.0} % · {:.0}–{:.0} %",
                busy.last(),
                busy.min,
                busy.max
            ),
            hist: busy,
            max: 100.0,
            grid: GRID_PCT,
            color: CYAN,
        });
    }
    if !vram.vals.is_empty() {
        v.push(Chart {
            id: "vram",
            title: format!(
                "{DIM}VRAM{RST}       now {:.1} GiB · {:.1}–{:.1}",
                vram.last(),
                vram.min,
                vram.max
            ),
            hist: vram,
            max: 24.0,
            grid: GRID_VRAM,
            color: GRN,
        });
    }
    if !power.vals.is_empty() {
        v.push(Chart {
            id: "power",
            title: format!(
                "{DIM}CARD POWER{RST} now {:.0} W · {:.0}–{:.0} W",
                power.last(),
                power.min,
                power.max
            ),
            hist: power,
            max: 400.0,
            grid: GRID_WATT,
            color: MAG,
        });
    }
    if !ctx.vals.is_empty() {
        v.push(Chart {
            id: "ctx",
            title: format!(
                "{DIM}CONTEXT{RST}    now {:.0} % · {:.0}–{:.0} % of window",
                ctx.last(),
                ctx.min,
                ctx.max
            ),
            hist: ctx,
            max: 100.0,
            grid: GRID_PCT,
            color: YLW,
        });
    }
    v.push(Chart {
        id: "decode",
        title: format!(
            "{DIM}DECODE{RST}     now {live:.0} · {:.0}–{:.0} tok/s",
            decode.min, decode.max
        ),
        hist: decode,
        max: 550.0,
        grid: GRID_TOK,
        color: rate_color(live),
    });
    if !temp.vals.is_empty() {
        let j = temp.last();
        v.push(Chart {
            id: "temp",
            title: format!(
                "{DIM}JUNCTION{RST}   now {j:.0} °C · {:.0}–{:.0} °C",
                temp.min, temp.max
            ),
            hist: temp,
            max: 110.0,
            grid: GRID_C,
            color: if j >= 90.0 {
                RED
            } else if j >= 70.0 {
                YLW
            } else {
                CYAN
            },
        });
    }
    v
}
