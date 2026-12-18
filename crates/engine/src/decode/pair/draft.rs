//! Both sequences' draft steps in one submission.

use super::*;

impl<'g> Decoder<'g> {
    /// [`Decoder::draft`] for both sequences in one submission: `a` for the decoder's sequence, `b`
    /// for the other (`None`: nothing for that one; 0 drafts: its MTP cache only; at most 2 drafts).
    pub fn pair_draft(
        &mut self,
        a: DraftAsk,
        b: DraftAsk,
    ) -> Result<([Vec<Pick>; 2], Option<gpu::Timings>)> {
        let other = self.pair.as_ref().expect("pair_on() first").other;
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let row = 8192 * 4;
        let st = self.step.addr;
        // per sequence: (first hidden row, catch-up columns, its first column in the last window)
        let mut src: [Option<(u64, u32, u32)>; 2] = [None, None];
        if let Some((_, pos, depth)) = a {
            assert!(depth <= 2 && pos as usize + depth.max(1) <= self.ctx as usize);
            let n = match self.h_src {
                HSrc::Win { n, .. } => n,
                _ => 1,
            };
            self.tier_before(tier::MTP, pos + 1 - n, n - 1 + depth.max(1) as u32)?;
            src[0] = Some(match self.h_src {
                HSrc::Zero => {
                    assert_eq!((pos, self.mtp_pos), (0, 0), "empty sequence");
                    (st + STEP_MTP_H, 0, 0)
                }
                HSrc::Plain { next } => {
                    assert_eq!((pos, self.mtp_pos), (next, next), "MTP cache behind");
                    (self.res_final, 0, 0)
                }
                HSrc::Win { pos0, n } => {
                    assert_eq!(
                        (pos, self.mtp_pos),
                        (pos0 + n, pos0 + 1),
                        "MTP cache behind"
                    );
                    (self.win_last.1 + (n as u64 - 1) * row, n - 1, 0)
                }
                HSrc::Chunk { next } => {
                    assert_eq!((pos, self.mtp_pos), (next, next), "MTP cache behind");
                    (self.pf_last.1 + (self.pf_last.0 as u64 - 1) * row, 0, 0)
                }
                HSrc::Lost => panic!("no hidden row: the last window was not accepted"),
            });
        }
        if let Some((_, pos, depth)) = b {
            assert!(depth <= 2 && pos as usize + depth.max(1) <= self.ctx as usize);
            let s = self.seats[other].as_ref().unwrap();
            assert_eq!(s.awaiting, 0, "pair_accept() the last window first");
            let (h, mtp_pos, c0) = (s.h_src, s.mtp_pos, s.c0);
            let n = match h {
                HSrc::Win { n, .. } => n,
                _ => 1,
            };
            self.on_seat(other, |d| {
                d.tier_before(tier::MTP, pos + 1 - n, n - 1 + depth.max(1) as u32)
            })?;
            src[1] = Some(match h {
                HSrc::Plain { next } => {
                    assert_eq!((pos, mtp_pos), (next, next), "MTP cache behind");
                    let home = self.homes[other].addr + HOME[0].next_multiple_of(256);
                    (home, 0, 0)
                }
                HSrc::Win { pos0, n } => {
                    assert_eq!((pos, mtp_pos), (pos0 + n, pos0 + 1), "MTP cache behind");
                    (self.win_last.1 + (c0 + n - 1) as u64 * row, n - 1, c0)
                }
                h => panic!("the waiting sequence has no hidden row ({h:?})"),
            });
        }
        let asks = [a, b];
        if asks.iter().flatten().any(|x| x.2 > 0) {
            let (t, g) = (std::time::Instant::now(), self.gpu.clock());
            self.shortlist_sync()?;
            self.host.sync_s += t.elapsed().as_secs_f64();
            self.host.sync_gpu += self.gpu.clock() - g;
        }
        let form = self.pair_form();
        let mut key = [0u64; 9];
        for q in 0..2 {
            if let (Some((h, n, c0)), Some((_, _, depth))) = (src[q], asks[q]) {
                key[4 * q..4 * q + 4].copy_from_slice(&[h, n as u64, c0 as u64, depth as u64 + 1]);
            }
        }
        key[8] = u64::from(form.0) | u64::from(form.1) << 1;
        // step-buffer slots of sequence q: positions 8 q .., its token at word 4 q, outputs 2 q ..
        let slot = |q: u64, i: u64| st + STEP_MTP_POS + 16 * (8 * q + i);
        let out = |q: u64, i: u64| st + STEP_MTP_OUT + (2 * q + i) * STEP_MTP_OUT_STRIDE;
        if !self.pair.as_ref().unwrap().drafts.contains_key(&key) {
            let caches = [self.mtp.cache, self.pair.as_ref().unwrap().mtp];
            let win = self.win_last.1;
            let cmd = self.in_form(form, |d| -> Result<Commands<'g>> {
                let mut r: Recorder<'g> = if d.span && !d.timed {
                    d.gpu.record_span()?
                } else {
                    d.gpu.record(d.timed)?
                };
                for q in 0..2 {
                    let (Some((h0, n_catch, c0)), Some((_, _, depth))) = (src[q], asks[q]) else {
                        continue;
                    };
                    let (qq, c0) = (q as u64, c0 as u64);
                    for k in 1..=n_catch as u64 {
                        d.record_mtp_step_on(
                            &mut r,
                            st + STEP_WIN_TOK + 4 * (c0 + k),
                            slot(qq, k - 1),
                            win + (c0 + k - 1) * row,
                            MtpRun::Cell,
                            caches[q],
                        );
                    }
                    let (mut t, mut h) = (st + STEP_MTP_TOK + 16 * qq, h0);
                    for i in 0..depth.max(1) as u64 {
                        let run = if depth == 0 {
                            MtpRun::Cell
                        } else {
                            MtpRun::Draft(out(qq, i))
                        };
                        h = d.record_mtp_step_on(
                            &mut r,
                            t,
                            slot(qq, n_catch as u64 + i),
                            h,
                            run,
                            caches[q],
                        );
                        t = out(qq, i);
                    }
                }
                r.barrier_host();
                r.finish()
            })?;
            self.pair.as_mut().unwrap().drafts.insert(key, cmd);
        }
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between submissions.
        let buf = unsafe { self.step.bytes_mut() };
        if a.is_some() && self.h_src == HSrc::Zero {
            buf[STEP_MTP_H as usize..][..8192 * 4].fill(0);
        }
        for q in 0..2 {
            let (Some((_, n_catch, _)), Some((tok, pos, depth))) = (src[q], asks[q]) else {
                continue;
            };
            let o = STEP_MTP_TOK as usize + 16 * q;
            buf[o..o + 4].copy_from_slice(&tok.to_le_bytes());
            let first = pos - n_catch;
            for i in 0..n_catch + depth.max(1) as u32 {
                let o = (STEP_MTP_POS + 16 * (8 * q as u64 + i as u64)) as usize;
                buf[o..o + 4].copy_from_slice(&(first + i).to_le_bytes());
            }
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let t = self.gpu.run(&self.pair.as_ref().unwrap().drafts[&key])?;
        if let Some((_, pos, _)) = a {
            self.mtp_pos = pos + 1;
        }
        if let Some((_, pos, _)) = b {
            self.seats[other].as_mut().unwrap().mtp_pos = pos + 1;
        }
        let tr = std::time::Instant::now();
        // SAFETY: as above
        let buf = unsafe { self.step.bytes_mut() };
        let outs = [0usize, 1].map(|q| {
            (0..asks[q].map_or(0, |x| x.2) as u64)
                .map(|i| {
                    let o = (STEP_MTP_OUT + (2 * q as u64 + i) * STEP_MTP_OUT_STRIDE) as usize;
                    Pick::from_bytes(&buf[o..])
                })
                .collect()
        });
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((outs, t))
    }
}
