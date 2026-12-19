//! The single-sequence decode API: `step` / `step_row` (one token) and the DSpark verify
//! `window` with `accept` / `flush` (lazy commit of the accepted columns).

use super::*;

impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    /// Decodes token `tok` at position `pos`, samples the next one, returns the sampler output.
    pub fn step(&mut self, tok: u32, pos: u32, p: &SampleParams) -> Result<SampleOut> {
        // host-side embedding row into the step buffer
        let row = quant::dequantize_rows(&self.model, &self.embd, tok as u64, 1);
        self.run_step(&row, tok, pos, p)
    }

    /// Decodes one cell whose embedding row comes from outside (phase 6): an image canvas cell feeds
    /// the tower's row instead of the lookup. `row` is 2048 f32; `tok` only lands in the step
    /// buffer's word 1 (nothing reads it here — the row is authoritative), `pos` is the cell index
    /// the caches advance by (the rope position comes from the [`MiniCpmDecoder::set_positions`]
    /// table, not from `pos`). Otherwise exactly [`MiniCpmDecoder::step`].
    pub fn step_row(&mut self, row: &[f32], tok: u32, pos: u32, p: &SampleParams) -> Result<SampleOut> {
        assert_eq!(row.len(), 2048, "embedding row is 2048 floats");
        self.run_step(row, tok, pos, p)
    }

    fn run_step(&mut self, row: &[f32], tok: u32, pos: u32, p: &SampleParams) -> Result<SampleOut> {
        assert!(pos < self.ctx, "position {pos} beyond the context {}", self.ctx);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if self.commit > 0 {
            self.flush()?;
        }
        if self.cmd.is_none() {
            self.record()?;
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_EMB as usize;
        for (i, v) in row.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = STEP_PARAMS as usize;
        b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        self.gpu.run(self.cmd.as_ref().unwrap())?;
        let o = STEP_OUT as usize;
        Ok(SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]))
    }

    // ---- verify window (phase 4: DSpark speculation) ----

    /// Decodes `toks` (1..=[`WIN_COLS`]) at positions `pos ..` in one run, sampling after each
    /// column (`prm` for every column — greedy). The attention cells are appended for all columns;
    /// the GDN states stay at the committed sequence: call [`MiniCpmDecoder::accept`] with the
    /// number of columns that join the sequence before the next window, which commits exactly those.
    pub fn window(&mut self, toks: &[u32], pos: u32, prm: &SampleParams) -> Result<Vec<SampleOut>> {
        let cols = toks.len();
        assert!((1..=WIN_COLS as usize).contains(&cols), "window of {cols} columns");
        assert!(
            pos as usize + cols <= self.ctx as usize,
            "window beyond the context"
        );
        assert_eq!(self.awaiting, 0, "accept() the previous window first");
        if self.cmd_win[cols - 1].is_none() {
            let mut r = self.gpu.record(self.timed)?;
            self.record_window_into(&mut r, cols as u32)?;
            self.cmd_win[cols - 1] = Some(r.finish()?);
        }
        // host side: position, the commit count of the previous window, tokens, embedding rows, params
        let mut emb = Vec::with_capacity(cols * 2048);
        for &t in toks {
            emb.extend(quant::dequantize_rows(&self.model, &self.embd, t as u64, 1));
        }
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[WSTEP_COMMIT as usize..WSTEP_COMMIT as usize + 4].copy_from_slice(&self.commit.to_le_bytes());
        for (c, &t) in toks.iter().enumerate() {
            let o = (WSTEP_TOK + 4 * c as u64) as usize;
            b[o..o + 4].copy_from_slice(&t.to_le_bytes());
        }
        let o = STEP_EMB as usize;
        for (i, v) in emb.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for c in 0..cols {
            let o = (wstep_params(self.seq_cap as u64) + c as u64 * WSTEP_PARAMS_STRIDE) as usize;
            b[o..o + prm.as_bytes().len()].copy_from_slice(prm.as_bytes());
        }
        self.gpu.run(self.cmd_win[cols - 1].as_ref().unwrap())?;
        let outs = (0..cols)
            .map(|c| {
                let o = (wstep_out(self.seq_cap as u64) + c as u64 * WSTEP_OUT_STRIDE) as usize;
                SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
            })
            .collect();
        self.commit = 0;
        self.awaiting = cols as u32;
        Ok(outs)
    }

    /// Declares the first `n` columns of the last window part of the sequence (0 = none). The next
    /// window (or [`MiniCpmDecoder::flush`]) commits them into the recurrent state; the other
    /// columns leave no trace (their attention cells are rewritten before anything reads them).
    pub fn accept(&mut self, n: u32) {
        assert!(n <= self.awaiting, "accept({n}) of {} open columns", self.awaiting);
        self.commit = n;
        self.awaiting = 0;
    }

    /// Commits the accepted columns of the last window into the recurrent state now, instead of
    /// leaving it to the next window (a plain [`MiniCpmDecoder::step`] does it by itself).
    pub fn flush(&mut self) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if self.commit == 0 {
            return Ok(());
        }
        if self.cmd_flush.is_none() {
            let mut r = self.gpu.record(self.timed)?;
            let mut gdn_i = 0usize;
            for l in self.layers.iter() {
                if let Mixer::Gdn(g) = &l.mixer {
                    let state = self.states + gdn_i as u64 * GdnState::BYTES;
                    let store = self.stores[gdn_i];
                    gdn_i += 1;
                    // cols = 0: the commit only — the kernels read the stores and the step word 2
                    r.dispatch(
                        &self.gdn.conv_win,
                        [64, 1, 1],
                        &ConvWinArgs {
                            step: self.step.addr,
                            qkv: self.wgdn.qkvz,
                            w: g.conv,
                            win: GdnState::win(state),
                            out: self.wgdn.qkv,
                            store: store.raw,
                            eps: self.eps,
                            cols: 0,
                            stride: 12288,
                            pad: 0,
                        },
                    );
                    r.dispatch(
                        &self.gdn.delta_win,
                        [4, 32, 1],
                        &DeltaWinArgs {
                            s: state,
                            step: self.step.addr,
                            qkv: self.wgdn.qkv,
                            ba: self.wgdn.ba,
                            st_qkv: store.qkv,
                            st_ba: store.ba,
                            dt_bias: g.dt_bias,
                            a: g.a,
                            o: self.wgdn.o,
                            cols: 0,
                            pad: 0,
                        },
                    );
                }
            }
            r.barrier();
            self.cmd_flush = Some(r.finish()?);
        }
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.step.bytes_mut() };
        b[WSTEP_COMMIT as usize..WSTEP_COMMIT as usize + 4].copy_from_slice(&self.commit.to_le_bytes());
        self.gpu.run(self.cmd_flush.as_ref().unwrap())?;
        self.commit = 0;
        Ok(())
    }

    // ---- batched windows (phase 8, item 9): several sequences in one forward ----

}
