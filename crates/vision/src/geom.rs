//! Geometry of the tower's patch grid, shared by the fp32 reference and the GPU tower's host side:
//! the merge order of patches, the 2-D RoPE angles and the resized position table
//! (`research/01-model-spec.md` §13.2).

/// `(py, px)` of patch `t` in merge order on a grid `pw` patches wide: groups of 2 × 2 row-major, inside a
/// group (dy, dx) = (0,0) (0,1) (1,0) (1,1).
pub fn patch_yx(t: usize, pw: usize) -> (usize, usize) {
    let (b, r) = (t / 4, t % 4);
    (2 * (b / (pw / 2)) + r / 2, 2 * (b % (pw / 2)) + r % 2)
}

/// The cos / sin table of one patch for `pairs` rotations per head: pair j < pairs / 2 turns by `y · s^j`,
/// pair pairs / 2 + j by `x · s^j`, `s = 10000^(-2 / pairs)`, the angles built by repeated f32
/// multiplication as ggml does (`GGML_ROPE_TYPE_VISION`).
pub fn rope_2d(y: usize, x: usize, pairs: usize) -> Vec<(f32, f32)> {
    let scale = 10000f32.powf(-2.0 / pairs as f32);
    let mut out = Vec::with_capacity(pairs);
    for p in [y, x] {
        let mut th = p as f32;
        for _ in 0..pairs / 2 {
            out.push((th.cos(), th.sin()));
            th *= scale;
        }
    }
    out
}

/// The learned position table (`side × side` rows of `d` floats, row = `side · y + x`) resized to a grid of
/// `pw × ph` patches: as is when the grid is `side × side`, else bilinear with aligned corners
/// (`ggml_interpolate`, f32 arithmetic).
pub struct PosTable<'a> {
    pub table: &'a [f32],
    pub side: usize,
    pub d: usize,
    pub pw: usize,
    pub ph: usize,
}

impl PosTable<'_> {
    fn tap(&self, i: usize, n_out: usize) -> (usize, usize, f32) {
        let s = self.side;
        let f = if n_out > 1 {
            (n_out - 1) as f32 / (s - 1) as f32
        } else {
            n_out as f32 / s as f32
        };
        let v = i as f32 / f;
        let i0 = (v.floor() as i64).clamp(0, s as i64 - 1) as usize;
        let i1 = (v.floor() as i64 + 1).clamp(0, s as i64 - 1) as usize;
        (i0, i1, (v - i0 as f32).clamp(0.0, 1.0))
    }

    /// Adds the position row of patch `(py, px)` to `out` (`d` floats).
    pub fn add(&self, py: usize, px: usize, out: &mut [f32]) {
        let (s, d) = (self.side, self.d);
        if self.pw == s && self.ph == s {
            let r = &self.table[(py * s + px) * d..][..d];
            out.iter_mut().zip(r).for_each(|(o, v)| *o += v);
            return;
        }
        let (x0, x1, dx) = self.tap(px, self.pw);
        let (y0, y1, dy) = self.tap(py, self.ph);
        let at = |y: usize, x: usize, i: usize| self.table[(y * s + x) * d + i];
        for (i, o) in out.iter_mut().enumerate() {
            *o += at(y0, x0, i) * (1.0 - dx) * (1.0 - dy)
                + at(y0, x1, i) * dx * (1.0 - dy)
                + at(y1, x0, i) * (1.0 - dx) * dy
                + at(y1, x1, i) * dx * dy;
        }
    }
}
