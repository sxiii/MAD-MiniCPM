//! A verify window whose columns belong to two sequences (TODO MA1): a timing experiment, not a serving
//! path. The second sequence lives on its own state blocks, conv histories, commit stores and attention
//! caches, made as a copy of the decoder's sequence by [`Decoder::split_on`]; a split window records the
//! weight-bound kernels (mat-vecs, mixers, router, experts, head, sampler) once over all columns and the
//! sequence-bound ones (`gdn_conv_win`, `gdn_delta_win`, the store copy of `gdn_gnorm`, `ple_mix_win`,
//! `attn_prep`, score, top-k, `attn_sparse`) once per sequence on its columns.
//!
//! Untiered caches only, no MTP cache, no checkpoints, no expert log: `--test window_ab AB_SET=ma`
//! measures what such a window costs against one sequence's window of the same column count.

use super::*;

/// Step-buffer offset of the second sequence's header: word 0 = the position of its first column, word
/// 2 = the columns of its previous window to commit (free between the MTP hidden row and the window's
/// PLE rows).
pub const STEP_SEQ_B: u64 = 49152;

/// The second sequence of [`Decoder::window_split`].
pub(super) struct Split<'g> {
    /// GDN state blocks (the layout of `Decoder::states`), then the PLE conv history and the stores.
    states: Buffer,
    extra: Arena,
    pub(super) ple_win: u64,
    pub(super) ple_store: u64,
    pub(super) gdn_stores: Vec<Option<GdnStore>>,
    /// Per trunk layer: its attention cache.
    caches: Vec<Buffer>,
    pub(super) attn: Vec<Option<AttnCache>>,
    /// Recorded windows by (columns of the first sequence, columns of the second).
    pub(super) cmds: HashMap<(u32, u32), (Commands<'g>, u64)>,
    /// Columns of its last window to commit / still open.
    commit: u32,
    awaiting: u32,
    /// Its MTP cache, how far that is filled, where its last hidden row is, and its first column and
    /// position in the last window (TODO MA3 research: [`Decoder::draft_pair`]).
    mtp_buf: Buffer,
    pub(super) mtp: AttnCache,
    pub(super) mtp_pos: u32,
    pub(super) h_src: HSrc,
    pub(super) c0: u32,
    win_pos: u32,
    /// Recorded draft submissions of both sequences ([`Decoder::draft_pair`]).
    pub(super) drafts: HashMap<[u64; 6], Commands<'g>>,
}

impl<'g> Split<'g> {
    /// What a window's recording needs of the second sequence (`mpos`: the decoder's table).
    pub(super) fn second(&self, mpos: u64) -> pair::Second<'_> {
        pair::Second {
            ple_win: self.ple_win,
            ple_store: self.ple_store,
            gdn_stores: &self.gdn_stores,
            states: self.states.addr,
            attn: &self.attn,
            mpos,
        }
    }
}

impl<'g> Decoder<'g> {
    /// Gives the decoder a second sequence: a copy of the one it holds now (recurrent state, PLE conv
    /// history, the ten trunk attention caches; 1.4 GiB at 65536 F16 cells). Commits what is pending
    /// first. Again: the copy is taken anew.
    pub fn split_on(&mut self) -> Result<()> {
        assert_eq!(self.kv_hot, self.ctx, "split windows: untiered caches only");
        assert!(self.mpos.is_none(), "split windows: text only");
        self.flush()?;
        if self.split.is_none() {
            let g = self.gpu;
            let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
            let store: u64 = GdnStore::BYTES
                .iter()
                .map(|b| b.next_multiple_of(256))
                .sum();
            let states = g.buffer(Heap::Device, self.states.buffer.size)?;
            let mut extra = g.arena(
                Heap::Device,
                WIN_BYTES.next_multiple_of(256) + STORE_BYTES.next_multiple_of(256) + n_gdn * store,
            )?;
            let ple_win = extra.alloc(WIN_BYTES)?.addr;
            let ple_store = extra.alloc(STORE_BYTES)?.addr;
            let mut gdn_stores = Vec::with_capacity(N_LAYER);
            let mut caches = Vec::new();
            let mut attn = Vec::with_capacity(N_LAYER);
            for l in &self.layers {
                match &l.mixer {
                    Mixer::Gdn(..) => {
                        gdn_stores.push(Some(GdnStore {
                            raw: extra.alloc(GdnStore::BYTES[0])?.addr,
                            qkv: extra.alloc(GdnStore::BYTES[1])?.addr,
                            ba: extra.alloc(GdnStore::BYTES[2])?.addr,
                        }));
                        attn.push(None);
                    }
                    Mixer::Attn(_, c) => {
                        let b = match g.buffer(Heap::Device, AttnCache::bytes(c.ctx, c.q8)) {
                            Ok(b) => b,
                            Err(e) => {
                                for b in caches {
                                    g.free(b);
                                }
                                g.free(states);
                                g.free(extra.buffer);
                                return Err(e);
                            }
                        };
                        attn.push(Some(AttnCache { base: b.addr, ..*c }));
                        caches.push(b);
                        gdn_stores.push(None);
                    }
                }
            }
            let mc = self.mtp.cache;
            let mtp_buf = match g.buffer(Heap::Device, AttnCache::bytes(mc.ctx, mc.q8)) {
                Ok(b) => b,
                Err(e) => {
                    for b in caches {
                        g.free(b);
                    }
                    g.free(states);
                    g.free(extra.buffer);
                    return Err(e);
                }
            };
            self.split = Some(Split {
                mtp: AttnCache {
                    base: mtp_buf.addr,
                    ..mc
                },
                mtp_buf,
                mtp_pos: 0,
                h_src: HSrc::Lost,
                c0: 0,
                win_pos: 0,
                drafts: HashMap::new(),
                states,
                extra,
                ple_win,
                ple_store,
                gdn_stores,
                caches,
                attn,
                cmds: HashMap::new(),
                commit: 0,
                awaiting: 0,
            });
        }
        let (h_src, mtp_pos) = (self.h_src, self.mtp_pos);
        let sp = self.split.as_mut().unwrap();
        (sp.commit, sp.awaiting) = (0, 0);
        // the copy's last hidden row is the first's: the same columns of the last window
        (sp.h_src, sp.mtp_pos, sp.c0) = (h_src, mtp_pos, 0);
        let sp = self.split.as_ref().unwrap();
        let mtp_first = &self.caches[sp.caches.len()];
        let (first, scratch, win) = (&self.states.buffer, &self.scratch.buffer, self.ple_win);
        let trunk: Vec<&Buffer> = self.caches.iter().take(sp.caches.len()).collect();
        self.gpu.once(|r| {
            r.copy(first, 0, &sp.states, 0, first.size);
            let eb = &sp.extra.buffer;
            r.copy(
                scratch,
                win - scratch.addr,
                eb,
                sp.ple_win - eb.addr,
                WIN_BYTES,
            );
            // the stores are read only for columns to commit: none yet
            for (src, dst) in trunk.iter().zip(&sp.caches) {
                r.copy(src, 0, dst, 0, src.size);
            }
            r.copy(mtp_first, 0, &sp.mtp_buf, 0, mtp_first.size);
        })
    }

    /// Frees the second sequence.
    pub fn split_off(&mut self) {
        if let Some(mut sp) = self.split.take() {
            sp.cmds.clear();
            sp.drafts.clear();
            let g = self.gpu;
            g.free(sp.mtp_buf);
            g.free(sp.states);
            g.free(sp.extra.buffer);
            for b in sp.caches {
                g.free(b);
            }
        }
    }

    /// One window over both sequences: `a` = (tokens, position of the first) for the decoder's own
    /// sequence, `b` for the second ([`Decoder::split_on`]); 1 ..= 3 columns each, at most [`MAX_COLS`]
    /// together. `ples` / `params`: the columns' gathered PLE rows and sampler parameters, `a`'s first.
    /// Before the next window: [`Decoder::accept`] for `a`'s columns, [`Decoder::accept_split`] for
    /// `b`'s. Returns every column's pick and the GPU timings.
    pub fn window_split(
        &mut self,
        a: (&[u32], u32),
        b: (&[u32], u32),
        ples: &[f32],
        params: &[SampleParams],
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        let (na, nb) = (a.0.len(), b.0.len());
        let cols = na + nb;
        assert!(
            na >= 1 && nb >= 1 && cols <= MAX_COLS,
            "{na} + {nb} columns"
        );
        assert!((a.1 as usize + na).max(b.1 as usize + nb) <= self.ctx as usize);
        assert_eq!((ples.len(), params.len()), (cols * 2048, cols));
        assert_eq!(self.awaiting, 0, "accept() the previous window first");
        let commit_b = {
            let sp = self.split.as_ref().expect("split_on() first");
            assert_eq!(sp.awaiting, 0, "accept_split() the previous window first");
            sp.commit
        };
        let key = (na as u32, nb as u32);
        if !self.split.as_ref().unwrap().cmds.contains_key(&key) {
            let c = self.record_window(cols as u32, false, false, Some(key))?;
            self.split.as_mut().unwrap().cmds.insert(key, c);
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let buf = unsafe { self.step.bytes_mut() };
        let cw = STEP_COMMIT_WORD as usize * 4;
        for (o, pos, commit) in [(0, a.1, self.commit), (STEP_SEQ_B as usize, b.1, commit_b)] {
            buf[o..o + 4].copy_from_slice(&pos.to_le_bytes());
            buf[o + cw..o + cw + 4].copy_from_slice(&commit.to_le_bytes());
        }
        for (c, t) in a.0.iter().chain(b.0).enumerate() {
            let o = STEP_WIN_TOK as usize + 4 * c;
            buf[o..o + 4].copy_from_slice(&t.to_le_bytes());
        }
        let o = STEP_WIN_PLE as usize;
        for (i, v) in ples.iter().enumerate() {
            buf[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (c, p) in params.iter().enumerate() {
            let o = (STEP_WIN_PARAMS + c as u64 * STEP_WIN_PARAMS_STRIDE) as usize;
            buf[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        }
        let (cmd, res) = &self.split.as_ref().unwrap().cmds[&key];
        let t = self.gpu.run(cmd)?;
        self.win_last = (cols as u32, *res);
        self.win_pos = a.1;
        self.h_src = HSrc::Lost;
        self.commit = 0;
        self.awaiting = na as u32;
        let sp = self.split.as_mut().unwrap();
        (sp.commit, sp.awaiting) = (0, nb as u32);
        (sp.h_src, sp.c0, sp.win_pos) = (HSrc::Lost, na as u32, b.1);
        // SAFETY: as above
        let buf = unsafe { self.step.bytes_mut() };
        let outs = (0..cols)
            .map(|c| {
                Pick::from_bytes(&buf[(STEP_WIN_OUT + c as u64 * STEP_WIN_OUT_STRIDE) as usize..])
            })
            .collect();
        Ok((outs, t))
    }

    /// [`Decoder::accept`] for the second sequence's columns of the last split window.
    pub fn accept_split(&mut self, n: u32) {
        let sp = self.split.as_mut().expect("split_on() first");
        assert!(n <= sp.awaiting, "accept_split({n}) of {}", sp.awaiting);
        (sp.commit, sp.awaiting) = (n, 0);
        if n > 0 {
            sp.h_src = HSrc::Win {
                pos0: sp.win_pos,
                n,
            };
        }
    }

    /// [`Decoder::draft`] for both sequences in one submission (TODO MA3 research): `a` = (token about
    /// to be decoded, its position) of the decoder's sequence, `b` of the second; `depth` greedy drafts
    /// each (0 = their MTP caches only, at most 2). Both must come from a window with accepted columns.
    pub fn draft_pair(
        &mut self,
        a: (u32, u32),
        b: (u32, u32),
        depth: usize,
    ) -> Result<([Vec<Pick>; 2], Option<gpu::Timings>)> {
        assert!(depth <= 2, "at most 2 drafts per sequence");
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let sp = self.split.as_ref().expect("split_on() first");
        assert_eq!(sp.awaiting, 0, "accept_split() the last window first");
        // per sequence: (first hidden row, catch-up columns, its first column in the window)
        let src = |h: HSrc, c0: u32, pos: u32, mtp_pos: u32| match h {
            HSrc::Win { pos0, n } => {
                assert_eq!((pos, mtp_pos), (pos0 + n, pos0 + 1), "MTP cache behind");
                (self.win_last.1 + (c0 + n - 1) as u64 * 8192 * 4, n - 1, c0)
            }
            h => panic!("draft_pair after a window with accepted columns only ({h:?})"),
        };
        let seqs = [
            (src(self.h_src, 0, a.1, self.mtp_pos), self.mtp.cache, a),
            (src(sp.h_src, sp.c0, b.1, sp.mtp_pos), sp.mtp, b),
        ];
        if depth > 0 {
            self.shortlist_sync()?;
        }
        let sp = self.split.as_ref().unwrap();
        let [(sa, ..), (sb, ..)] = seqs;
        let key = [
            sa.0,
            sa.1 as u64,
            sb.0,
            sb.1 as u64,
            sb.2 as u64,
            depth as u64,
        ];
        let st = self.step.addr;
        // step-buffer slots of sequence q: positions 8 q .., its token at word 4 q, outputs 2 q ..
        let slot = |q: u64, i: u64| st + STEP_MTP_POS + 16 * (8 * q + i);
        let out = |q: u64, i: u64| st + STEP_MTP_OUT + (2 * q + i) * STEP_MTP_OUT_STRIDE;
        if !sp.drafts.contains_key(&key) {
            let mut r: Recorder<'g> = if self.span && !self.timed {
                self.gpu.record_span()?
            } else {
                self.gpu.record(self.timed)?
            };
            for (q, ((h0, n_catch, c0), cache, _)) in seqs.iter().enumerate() {
                let (q, c0) = (q as u64, *c0 as u64);
                for k in 1..=*n_catch as u64 {
                    self.record_mtp_step_on(
                        &mut r,
                        st + STEP_WIN_TOK + 4 * (c0 + k),
                        slot(q, k - 1),
                        self.win_last.1 + (c0 + k - 1) * 8192 * 4,
                        MtpRun::Cell,
                        *cache,
                    );
                }
                let (mut t, mut h) = (st + STEP_MTP_TOK + 16 * q, *h0);
                for i in 0..depth.max(1) as u64 {
                    let run = if depth == 0 {
                        MtpRun::Cell
                    } else {
                        MtpRun::Draft(out(q, i))
                    };
                    h = self.record_mtp_step_on(
                        &mut r,
                        t,
                        slot(q, *n_catch as u64 + i),
                        h,
                        run,
                        *cache,
                    );
                    t = out(q, i);
                }
            }
            r.barrier_host();
            let c = r.finish()?;
            self.split.as_mut().unwrap().drafts.insert(key, c);
        }
        // SAFETY: the GPU is idle between submissions.
        let buf = unsafe { self.step.bytes_mut() };
        for (q, ((_, n_catch, _), _, (tok, pos))) in seqs.iter().enumerate() {
            let o = STEP_MTP_TOK as usize + 16 * q;
            buf[o..o + 4].copy_from_slice(&tok.to_le_bytes());
            let first = pos - n_catch;
            for i in 0..n_catch + depth.max(1) as u32 {
                let o = (STEP_MTP_POS + 16 * (8 * q as u64 + i as u64)) as usize;
                buf[o..o + 4].copy_from_slice(&(first + i).to_le_bytes());
            }
        }
        let t = self.gpu.run(&self.split.as_ref().unwrap().drafts[&key])?;
        self.mtp_pos = a.1 + 1;
        self.split.as_mut().unwrap().mtp_pos = b.1 + 1;
        // SAFETY: as above
        let buf = unsafe { self.step.bytes_mut() };
        let outs = [0u64, 1].map(|q| {
            (0..depth as u64)
                .map(|i| {
                    let o = (STEP_MTP_OUT + (2 * q + i) * STEP_MTP_OUT_STRIDE) as usize;
                    Pick::from_bytes(&buf[o..])
                })
                .collect()
        });
        Ok((outs, t))
    }
}
