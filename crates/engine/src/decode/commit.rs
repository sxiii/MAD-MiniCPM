//! What follows a verify window: which columns join the sequence, their commit into the recurrent
//! state, and reads of the window's results.

use super::*;

impl<'g> Decoder<'g> {
    /// Declares the first `n` columns of the last window part of the sequence (0 = none). The next
    /// window commits them into the recurrent state; the other columns leave no trace (their attention
    /// cells are rewritten before anything reads them).
    pub fn accept(&mut self, n: u32) {
        assert!(
            n <= self.awaiting,
            "accept({n}) of {} open columns",
            self.awaiting
        );
        self.commit = n;
        self.awaiting = 0;
        if n > 0 {
            self.h_src = HSrc::Win {
                pos0: self.win_pos,
                n,
            };
        }
    }

    /// Commits the accepted columns of the last window into the recurrent state now (GDN states, conv
    /// windows, PLE history) instead of leaving it to the next window: needed before anything else reads
    /// that state (a plain [`Decoder::step`] does it by itself). No-op when nothing is pending.
    pub fn flush(&mut self) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if self.commit == 0 {
            return Ok(());
        }
        if self.cmd_flush.is_none() {
            let (k, s) = (&self.k, &self.ws);
            let step = self.step.addr;
            let mut r = self.gpu.record(false)?;
            for (il, l) in self.layers.iter().enumerate() {
                if let Mixer::Gdn(w, st) = &l.mixer {
                    let store = self.gdn_stores[il].as_ref().unwrap();
                    k.gdn
                        .record_commit(&mut r, w, &s.gdn, self.eps, *st, store, step);
                }
            }
            k.ple.record_commit(
                &mut r,
                &self.ple,
                &s.ple,
                step,
                self.ple_win,
                self.ple_store,
            );
            r.barrier_host();
            self.cmd_flush = Some(r.finish()?);
        }
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let o = STEP_COMMIT_WORD as usize * 4;
        b[o..o + 4].copy_from_slice(&self.commit.to_le_bytes());
        self.host.write_s += tw.elapsed().as_secs_f64();
        self.gpu.run(self.cmd_flush.as_ref().unwrap())?;
        self.commit = 0;
        Ok(())
    }

    /// Reads the logits of column `col` of the last window.
    pub fn window_logits(&self, col: u32) -> Result<Vec<f32>> {
        assert!(col < self.win_last.0);
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu.download(
            &self.wscratch.buffer,
            self.ws.logits + col as u64 * N_VOCAB as u64 * 4 - self.wscratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Reads `h_nextn` [8192] of column `col` of the last window.
    pub fn window_residual(&self, col: u32) -> Result<Vec<f32>> {
        assert!(col < self.win_last.0);
        let mut b = vec![0u8; 8192 * 4];
        self.gpu.download(
            &self.wscratch.buffer,
            self.win_last.1 + col as u64 * 8192 * 4 - self.wscratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}
