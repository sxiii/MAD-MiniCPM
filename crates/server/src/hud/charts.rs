//! The history charts of the control center: six series on fixed value scales, the grid lines of
//! those scales drawn through the trace, and a time ruler under every chart. Split out of `hud.rs`
//! (the length lint): the series, their specs, and the row layout live here; the sampling and the
//! screen composition stay in the parent.

use super::{DIM, Hist, RST, clip, vis};

/// One history chart: a title row, the trace on its fixed scale, the value grid, its colour.
pub(super) struct Chart<'a> {
    /// Selection key for the compact fallback grid (`load`, `power`, `decode`, `vram`, …).
    pub id: &'static str,
    pub title: String,
    pub hist: &'a Hist,
    /// The top of the scale. Fixed: a chart never rescales as old peaks scroll out.
    pub max: f64,
    /// The values the grid lines fall on (0 is the baseline and is left out).
    pub grid: &'static [f64],
    pub color: &'static str,
}

/// The fixed scales and their grid lines.
pub(super) const GRID_PCT: &[f64] = &[25.0, 50.0, 75.0, 100.0];
pub(super) const GRID_VRAM: &[f64] = &[6.0, 12.0, 18.0, 24.0];
pub(super) const GRID_WATT: &[f64] = &[50.0, 100.0, 200.0, 400.0];
pub(super) const GRID_TOK: &[f64] = &[130.0, 275.0, 550.0];
pub(super) const GRID_C: &[f64] = &[10.0, 30.0, 80.0, 110.0];

/// The history sampling rate: one sample every second frame of the ~10 Hz redraw. The time ruler
/// reads the window's span off this.
pub(super) const SAMPLE_HZ: f64 = 5.0;

/// One history window as `h` rows of filled cells, the newest sample rightmost — the nvtop idea at
/// `w` columns. Fewer samples than columns: the trace fills from the left until the history covers
/// the window, then scrolls. `grid`: the values whose rows carry a dim line under the trace. The
/// rows carry no indent; the caller composes them.
pub(super) fn area(
    vals: &[f64],
    max: f64,
    h: usize,
    color: &str,
    w: usize,
    grid: &[f64],
) -> Vec<String> {
    let max = max.max(1e-9);
    let mut cols = vec![0usize; w];
    let n = vals.len().min(w);
    for i in 0..n {
        let frac = (vals[vals.len() - n + i] / max).clamp(0.0, 1.0);
        cols[i] = (frac * h as f64).round() as usize;
    }
    if grid.is_empty() {
        return (0..h)
            .map(|r| {
                let row: String = cols
                    .iter()
                    .map(|&c| if h - 1 - r < c { '█' } else { ' ' })
                    .collect();
                format!("{color}{row}{RST}")
            })
            .collect();
    }
    // the rows the grid lines fall on; the trace is drawn over them
    let mut line = vec![false; h];
    for &v in grid {
        let r = h as i64 - (v / max * h as f64).round() as i64;
        if (0..h as i64).contains(&r) {
            line[r as usize] = true;
        }
    }
    (0..h)
        .map(|r| {
            let mut row = String::new();
            let mut cur = "";
            for &c in &cols {
                let (ch, col) = if h - 1 - r < c {
                    ('█', color)
                } else if line[r] {
                    ('─', DIM)
                } else {
                    (' ', "")
                };
                if col != cur {
                    row.push_str(RST);
                    row.push_str(col);
                    cur = col;
                }
                row.push(ch);
            }
            row.push_str(RST);
            row
        })
        .collect()
}

/// The series a chart plots at the time zoom `tz` (samples per column), at most `w` columns.
/// `tz = 1`: the last samples, one column each. `tz > 1` compresses — every column is the loudest
/// of the `tz` samples it spans, so the window covers `tz · w` samples of history; `tz < 1`
/// stretches — the recent samples fill the width, each spanning `1 / tz` columns. Like `area`, a
/// history shorter than the window fills from the left until it covers the window, then scrolls;
/// the newest sample is the last column.
pub(super) fn time_view(vals: &[f64], tz: f64, w: usize) -> Vec<f64> {
    if (tz - 1.0).abs() < f64::EPSILON {
        let n = vals.len().min(w);
        return vals[vals.len() - n..].to_vec();
    }
    if tz > 1.0 {
        let k = tz.round() as usize;
        let m = vals.len().min(w.saturating_mul(k));
        vals[vals.len() - m..]
            .chunks(k)
            .map(|c| c.iter().copied().fold(f64::MIN, f64::max))
            .collect()
    } else {
        let span = ((w as f64) * tz).round() as usize;
        let m = vals.len().min(span.max(1));
        let rep = (1.0 / tz).round() as usize;
        let tail = &vals[vals.len() - m..];
        let mut out = Vec::with_capacity(m * rep);
        for &v in tail {
            out.extend(std::iter::repeat_n(v, rep));
        }
        out
    }
}

/// One ruler label: how far back a column is, in the unit that reads best.
fn fmt_ago(t: f64) -> String {
    if t < 0.5 {
        "0".into()
    } else if t < 90.0 {
        format!("{}s", t.round())
    } else {
        format!("{:.1}m", t / 60.0)
    }
}

/// The time ruler under a chart: four labels of how far back each part of the window is, the
/// newest sample (the right edge) at 0. The window covers `colw · tzoom` samples at
/// [`SAMPLE_HZ`]; `<` / `>` widen or stretch it, and the labels follow.
pub(super) fn ruler(tzoom: f64, colw: usize) -> String {
    let span = colw as f64 * tzoom / SAMPLE_HZ;
    let mut cells = vec![' '; colw];
    // four labels, right to left, so a later one never overlaps an earlier one
    let mut right = colw;
    for frac in [1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0] {
        let text = fmt_ago(span * (1.0 - frac));
        let end = (colw as f64 * frac).round() as usize;
        let start = end.saturating_sub(text.chars().count());
        if start < right {
            for (i, c) in text.chars().enumerate() {
                if start + i < right {
                    cells[start + i] = c;
                }
            }
            right = start.saturating_sub(1);
        }
    }
    format!("{DIM}{}{RST}", cells.into_iter().collect::<String>())
}

fn pad(s: &str, w: usize) -> String {
    format!("{s}{}", " ".repeat(w.saturating_sub(vis(s))))
}

/// Append `charts` to the frame as rows of `per_row` charts: a title row, `h` trace rows and (with
/// `ruler`) a time ruler under each chart, charts `colw` columns wide with a two-column gutter
/// inside a two-column indent. The last row may hold fewer charts.
pub(super) fn push(
    l: &mut Vec<String>,
    charts: &[Chart],
    per_row: usize,
    h: usize,
    tzoom: f64,
    w: usize,
    ruler: bool,
) {
    let colw = w.saturating_sub(2 + 2 * (per_row - 1)) / per_row;
    let ru = ruler.then(|| self::ruler(tzoom, colw));
    for chunk in charts.chunks(per_row) {
        // the title row
        let mut row = String::from("  ");
        for (i, c) in chunk.iter().enumerate() {
            if i > 0 {
                row.push_str("  ");
            }
            row.push_str(&pad(&clip(&c.title, colw), colw));
        }
        l.push(row);
        // the traces
        let views: Vec<Vec<String>> = chunk
            .iter()
            .map(|c| {
                area(
                    &time_view(&c.hist.vals, tzoom, colw),
                    c.max,
                    h,
                    c.color,
                    colw,
                    c.grid,
                )
            })
            .collect();
        for r in 0..h {
            let mut row = String::from("  ");
            for (i, v) in views.iter().enumerate() {
                if i > 0 {
                    row.push_str("  ");
                }
                row.push_str(&pad(&v[r], colw));
            }
            l.push(row);
        }
        // the ruler
        if let Some(ru) = &ru {
            let mut row = String::from("  ");
            for i in 0..chunk.len() {
                if i > 0 {
                    row.push_str("  ");
                }
                row.push_str(&pad(ru, colw));
            }
            l.push(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The visible characters of a row: the ANSI colour escapes take no columns.
    fn cells(s: &str) -> Vec<char> {
        let mut out = Vec::new();
        let mut esc = false;
        for c in s.chars() {
            if esc {
                if c.is_ascii_alphabetic() {
                    esc = false;
                }
                continue;
            }
            if c == '\x1b' {
                esc = true;
                continue;
            }
            out.push(c);
        }
        out
    }

    #[test]
    fn area_fills_from_the_left_and_keeps_the_newest_rightmost() {
        // a history shorter than the window fills it from the left edge (the trace grows, then
        // scrolls once the window is full); the newest sample is always the rightmost column
        let rows = area(&[1.0, 0.5, 1.0], 1.0, 4, "", 8, &[]);
        assert_eq!(rows.len(), 4);
        let col = |r: usize, c: usize| cells(&rows[r])[c];
        // full-height samples (oldest and newest): every row
        assert_eq!(col(0, 0), '█');
        assert_eq!(col(3, 0), '█');
        assert_eq!(col(3, 2), '█'); // the newest sample sits at column 2 — left-aligned
        // the half sample: 2 of 4 rows, from the bottom
        assert_eq!(col(2, 1), '█');
        assert_eq!(col(1, 1), ' ');
        // right of the history: empty until the window fills and scrolls
        assert_eq!(col(3, 3), ' ');
        assert_eq!(col(0, 7), ' ');
    }

    #[test]
    fn area_draws_the_value_grid_under_the_trace() {
        // the grid lines fall on the rows their values map to (75 % of 8 rows is row 2 from the
        // top); with no trace they show across the width …
        let rows = area(&[0.0, 0.0], 100.0, 8, "", 2, &[75.0]);
        assert_eq!(cells(&rows[2]), vec!['─'; 2]);
        assert_eq!(cells(&rows[5]), vec![' '; 2]);
        // … and the trace is drawn over them: the full column covers the line, the empty one keeps it
        let rows = area(&[100.0, 0.0], 100.0, 8, "", 2, &[75.0]);
        assert_eq!(cells(&rows[2]), vec!['█', '─']);
        // a partial trace keeps the line beside it: the line runs the full width under the trace
        let rows = area(&[0.0, 50.0], 100.0, 8, "", 2, &[75.0]);
        assert_eq!(cells(&rows[2]), vec!['─'; 2]);
        assert_eq!(cells(&rows[3]), vec![' '; 2]); // between the line and the trace
    }

    #[test]
    fn time_view_compresses_and_stretches() {
        let vals: Vec<f64> = (0..100).map(|i| i as f64).collect();
        // 1:1 — the last samples, one column each, newest last
        assert_eq!(time_view(&vals, 1.0, 4), vec![96.0, 97.0, 98.0, 99.0]);
        // a short history fills from the left, as at 1:1
        assert_eq!(time_view(&vals[..2], 1.0, 4), vec![0.0, 1.0]);
        // ×2: each column is the loudest of two samples — twice the time in the same width
        assert_eq!(time_view(&vals, 2.0, 4), vec![93.0, 95.0, 97.0, 99.0]);
        assert_eq!(time_view(&vals[..8], 2.0, 4), vec![1.0, 3.0, 5.0, 7.0]);
        // ×64: 64 samples of history per column, the loudest of each; a short history is one
        // partial column of its own
        assert_eq!(time_view(&vals, 64.0, 2), vec![63.0, 99.0]);
        assert_eq!(time_view(&vals[..70], 64.0, 2), vec![63.0, 69.0]);
        // ×½: the recent samples stretch, each over two columns
        assert_eq!(time_view(&vals, 0.5, 4), vec![98.0, 98.0, 99.0, 99.0]);
        // a history shorter than the stretched window fills from the left
        assert_eq!(time_view(&vals[..1], 0.5, 4), vec![0.0, 0.0]);
        // ×⅛: eight samples stretched over the width — 64 columns, each sample over eight
        assert_eq!(
            time_view(&vals[..8], 0.125, 64),
            (0..8).flat_map(|i| [i as f64; 8]).collect::<Vec<_>>()
        );
    }

    #[test]
    fn fmt_ago_picks_the_unit() {
        assert_eq!(fmt_ago(0.2), "0");
        assert_eq!(fmt_ago(8.0), "8s");
        assert_eq!(fmt_ago(89.0), "89s");
        assert_eq!(fmt_ago(100.0), "1.7m");
        assert_eq!(fmt_ago(120.0), "2.0m");
    }

    #[test]
    fn ruler_labels_the_window_four_times() {
        // 40 columns at ×1: an 8 s window — 8s … 5s … 3s … 0, the newest at the right edge
        let r = cells(&ruler(1.0, 40));
        assert_eq!(&r[0..2], &['8', 's']);
        assert_eq!(&r[11..13], &['5', 's']);
        assert_eq!(&r[25..27], &['3', 's']);
        assert_eq!(r[39], '0');
        // ×2 doubles the window, ×½ halves it, and the labels follow
        let r = cells(&ruler(2.0, 40));
        assert_eq!(&r[0..3], &['1', '6', 's']);
        let r = cells(&ruler(0.5, 40));
        assert_eq!(&r[0..2], &['4', 's']);
    }
}
