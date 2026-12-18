//! Windows shared by two resident sequences (TODO MA3): while a pair is on ([`Decoder::pair_on`]),
//! the decoder's own sequence and one that waits ([`super::seat`]) are verified in the same window —
//! the weight-bound kernels (mat-vecs, mixers, router, experts, head, sampler) once over all columns,
//! the sequence-bound ones (GDN conv and delta rule, PLE mix, cache append, scores, top-k, sparse
//! attention) once per sequence on its columns — and drafted in the same submission before it.
//!
//! The second sequence is used where it waits: its state blocks, caches and commit stores are its
//! own, its PLE history and (until its first shared window) its last hidden row lie in its home
//! buffer. Between [`Decoder::pair_on`] and [`Decoder::pair_off`] it is not settled: its accepted
//! columns are committed by the next shared window and its hidden row is a column of the window
//! scratch, as for the decoder's own sequence. `pair_off` settles it again.
//!
//! Both sequences' kernels of one recording have one form (TODO T3): the ring forms unless both
//! sequences are shallow — they are right at every depth.

use super::seat::HOME;
use super::*;

mod draft;

/// The open pair.
pub(super) struct Pair<'g> {
    pub(super) other: usize,
    /// The other sequence's caches as the kernels take them: per trunk layer, and the MTP block's.
    attn: Vec<Option<AttnCache>>,
    pub(super) mtp: AttnCache,
    /// Shared windows by (columns of the decoder's sequence, of the other, shallow, one-pass top-k).
    wins: HashMap<(u32, u32, bool, bool), (Commands<'g>, u64)>,
    /// Draft submissions by what they read ([`Decoder::pair_draft`]).
    pub(super) drafts: HashMap<[u64; 9], Commands<'g>>,
    /// The other sequence's commit ([`Decoder::pair_off`]).
    flush: Option<Commands<'g>>,
}

impl Pair<'_> {
    pub(super) fn drop_cmds(&mut self) {
        self.wins.clear();
        self.drafts.clear();
        self.flush = None;
    }
}

/// The second sequence of a window as [`Decoder::record_window`] needs it.
pub(super) struct Second<'x> {
    pub(super) ple_win: u64,
    pub(super) ple_store: u64,
    pub(super) gdn_stores: &'x [Option<GdnStore>],
    /// Address of its state blocks (laid out as the decoder's).
    pub(super) states: u64,
    pub(super) attn: &'x [Option<AttnCache>],
    /// Its M-RoPE table (0 for a text decoder).
    pub(super) mpos: u64,
}

/// A sequence's draft request: (the token about to be decoded, its position, drafts).
pub type DraftAsk = Option<(u32, u32, usize)>;

impl<'g> Decoder<'g> {
    /// The resident sequence that shares windows with the decoder's, if a pair is on.
    pub fn pair_other(&self) -> Option<usize> {
        self.pair.as_ref().map(|p| p.other)
    }

    /// The second sequence of the window being recorded: the pair's, or the split experiment's.
    pub(super) fn second(&self) -> Option<Second<'_>> {
        if let Some(p) = &self.pair {
            let s = self.seats[p.other].as_ref().expect("a resident sequence");
            return Some(Second {
                ple_win: self.homes[p.other].addr,
                ple_store: s.ple_store,
                gdn_stores: &s.gdn_stores,
                states: s.states.buffer.addr,
                attn: &p.attn,
                mpos: s.mpos.as_ref().map_or(0, |b| b.addr),
            });
        }
        self.split.as_ref().map(|sp| sp.second(self.k.attn.mpos))
    }

    /// Runs `f` with resident sequence `b` in the decoder's fields (its buffers, tier bookkeeping,
    /// kernel forms and recordings) and puts everything back. Nothing is settled or copied: for the
    /// bookkeeping of a sequence that shares windows.
    pub(super) fn on_seat<R>(&mut self, b: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        let mut s = self.seats[b].take().expect("a resident sequence");
        let old = self.states.buffer.addr;
        self.seat_swap(&mut s);
        self.repoint(old);
        let r = f(self);
        let old = self.states.buffer.addr;
        self.seat_swap(&mut s);
        self.repoint(old);
        self.seats[b] = Some(s);
        r
    }

    /// From now on the decoder's sequence and resident sequence `other` share windows
    /// ([`Decoder::pair_draft`], [`Decoder::pair_window`]) until [`Decoder::pair_off`]. `other` is
    /// taken as it waits; the decoder's own sequence in whatever state it is.
    pub fn pair_on(&mut self, other: usize) -> Result<()> {
        assert!(self.pair.is_none() && self.split.is_none(), "a pair is on");
        assert!(other != self.seat && other < self.seq_count());
        let s = self.seats[other].as_ref().expect("a resident sequence");
        assert!(s.commit == 0 && s.awaiting == 0);
        // the recordings of the last time these two shared windows
        let key = (self.seat, other);
        if let Some(i) = (self.pair_idle.iter()).position(|p| (p.0, p.1.other) == key) {
            self.pair = Some(self.pair_idle.swap_remove(i).1);
            return Ok(());
        }
        let layout = self.cache_layout();
        let (mut c, mut h, mut sl) = (s.caches.iter(), s.hosts.iter(), s.slotbufs.iter());
        let mut next = || AttnCache {
            base: c.next().unwrap().addr,
            host: h.next().map_or(0, |b| b.addr),
            slot: sl.next().map_or(0, |b| b.addr),
            ..layout
        };
        let attn = (self.layers.iter())
            .map(|l| matches!(l.mixer, Mixer::Attn(..)).then(&mut next))
            .collect();
        let mtp = next();
        self.pair = Some(Pair {
            other,
            attn,
            mtp,
            wins: HashMap::new(),
            drafts: HashMap::new(),
            flush: None,
        });
        Ok(())
    }

    /// The kernel form both sequences' dispatches of a shared recording take: (shallow, one-pass
    /// top-k), each only if it is both sequences' own.
    pub(super) fn pair_form(&self) -> (bool, bool) {
        let b = self.seats[self.pair.as_ref().unwrap().other]
            .as_ref()
            .unwrap();
        let a = &self.k.attn;
        (a.shallow && b.forms.0, a.topk_one && b.forms.1)
    }

    /// Records with the attention kernels in `form`.
    pub(super) fn in_form<R>(&mut self, form: (bool, bool), f: impl FnOnce(&Self) -> R) -> R {
        let a = &mut self.k.attn;
        let own = (a.shallow, a.topk_one);
        (a.shallow, a.topk_one) = form;
        let r = f(self);
        let a = &mut self.k.attn;
        (a.shallow, a.topk_one) = own;
        r
    }

    /// One window over both sequences: `a` = (tokens, position of the first) for the decoder's own
    /// sequence, `b` for the other; 1 ..= 3 columns each, at most [`MAX_COLS`] together. `ples` /
    /// `params`: the columns' gathered PLE rows and sampler parameters, `a`'s first. Before the next
    /// window: [`Decoder::accept`] for `a`'s columns, [`Decoder::pair_accept`] for `b`'s. Every
    /// column is bit-identical to the same column of a window of its sequence alone.
    pub fn pair_window(
        &mut self,
        a: (&[u32], u32),
        b: (&[u32], u32),
        ples: &[f32],
        params: &[SampleParams],
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        let other = self.pair.as_ref().expect("pair_on() first").other;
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
            let s = self.seats[other].as_ref().unwrap();
            assert_eq!(s.awaiting, 0, "pair_accept() the previous window first");
            s.commit
        };
        self.tier_before(tier::TRUNK, a.1, na as u32)?;
        self.on_seat(other, |d| d.tier_before(tier::TRUNK, b.1, nb as u32))?;
        let form = self.pair_form();
        let key = (na as u32, nb as u32, form.0, form.1);
        if !self.pair.as_ref().unwrap().wins.contains_key(&key) {
            let c = self.in_form(form, |d| {
                d.record_window(cols as u32, false, false, Some((key.0, key.1)))
            })?;
            self.pair.as_mut().unwrap().wins.insert(key, c);
        }
        let tw = std::time::Instant::now();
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
        self.host.write_s += tw.elapsed().as_secs_f64();
        let (cmd, res) = &self.pair.as_ref().unwrap().wins[&key];
        let t = self.gpu.run(cmd)?;
        self.win_last = (cols as u32, *res);
        self.win_pos = a.1;
        self.h_src = HSrc::Lost;
        self.commit = 0;
        self.awaiting = na as u32;
        let s = self.seats[other].as_mut().unwrap();
        (s.commit, s.awaiting) = (0, nb as u32);
        (s.h_src, s.c0, s.win_pos) = (HSrc::Lost, na as u32, b.1);
        let tr = std::time::Instant::now();
        // SAFETY: as above
        let buf = unsafe { self.step.bytes_mut() };
        let outs = (0..cols)
            .map(|c| {
                Pick::from_bytes(&buf[(STEP_WIN_OUT + c as u64 * STEP_WIN_OUT_STRIDE) as usize..])
            })
            .collect();
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((outs, t))
    }

    /// [`Decoder::accept`] for the other sequence's columns of the last shared window.
    pub fn pair_accept(&mut self, n: u32) {
        if self.pair.is_none() {
            // the split experiment's second sequence
            return self.accept_split(n);
        }
        let other = self.pair.as_ref().unwrap().other;
        let s = self.seats[other].as_mut().unwrap();
        assert!(n <= s.awaiting, "pair_accept({n}) of {}", s.awaiting);
        (s.commit, s.awaiting) = (n, 0);
        if n > 0 {
            s.h_src = HSrc::Win { pos0: s.win_pos, n };
        }
    }

    /// Ends the pair: the other sequence is settled where it waits — `end` = (its length, the token
    /// at that position when its MTP cache is in use), as for [`Decoder::seq_switch`]; `None`: its
    /// state is not needed again. The decoder's own sequence goes on as it stands.
    pub fn pair_off(&mut self, end: Option<(u32, Option<u32>)>) -> Result<()> {
        let other = self.pair.as_ref().expect("no pair").other;
        let s = self.seats[other].as_ref().unwrap();
        assert_eq!(s.awaiting, 0, "pair_accept() the last window first");
        let (h, c0, commit) = (s.h_src, s.c0, s.commit);
        let Some((len, mtp_tok)) = end else {
            let s = self.seats[other].as_mut().unwrap();
            (s.commit, s.c0, s.win_pos, s.step_first) = (0, 0, 0, None);
            if s.h_src != HSrc::Zero {
                s.h_src = HSrc::Lost;
            }
            self.pair_keep();
            return Ok(());
        };
        if let HSrc::Win { pos0, n } = h {
            assert_eq!(len, pos0 + n, "the sequence's end");
            if let Some(tok) = mtp_tok {
                self.pair_draft(None, Some((tok, len, 0)))?;
            }
            let (ws, home) = (&self.wscratch.buffer, &self.homes[other]);
            let src = self.win_last.1 + (c0 + n - 1) as u64 * 8192 * 4 - ws.addr;
            let dst = HOME[0].next_multiple_of(256);
            self.gpu.once(|r| r.copy(ws, src, home, dst, 8192 * 4))?;
            let s = self.seats[other].as_mut().unwrap();
            s.h_src = HSrc::Plain { next: len };
            s.step_first = Some(len);
            if mtp_tok.is_some() {
                s.mtp_pos = len;
            }
        }
        if commit > 0 {
            if self.pair.as_ref().unwrap().flush.is_none() {
                let (k, ws) = (&self.k, &self.ws);
                let step = self.step.addr + STEP_SEQ_B;
                let s = self.seats[other].as_ref().unwrap();
                let (first, base) = (self.states.buffer.addr, s.states.buffer.addr);
                let mut r = self.gpu.record(false)?;
                for (il, l) in self.layers.iter().enumerate() {
                    if let Mixer::Gdn(w, st) = &l.mixer {
                        let store = s.gdn_stores[il].as_ref().unwrap();
                        k.gdn.record_commit(
                            &mut r,
                            w,
                            &ws.gdn,
                            self.eps,
                            *st - first + base,
                            store,
                            step,
                        );
                    }
                }
                k.ple.record_commit(
                    &mut r,
                    &self.ple,
                    &ws.ple,
                    step,
                    self.homes[other].addr,
                    s.ple_store,
                );
                r.barrier_host();
                self.pair.as_mut().unwrap().flush = Some(r.finish()?);
            }
            // SAFETY: the GPU is idle between steps (run waits for completion).
            let b = unsafe { self.step.bytes_mut() };
            let o = (STEP_SEQ_B + STEP_COMMIT_WORD * 4) as usize;
            b[o..o + 4].copy_from_slice(&commit.to_le_bytes());
            self.gpu
                .run(self.pair.as_ref().unwrap().flush.as_ref().unwrap())?;
        }
        let s = self.seats[other].as_mut().unwrap();
        (s.commit, s.c0, s.win_pos) = (0, 0, 0);
        self.pair_keep();
        Ok(())
    }

    /// Puts the pair away with its recordings: the next [`Decoder::pair_on`] of the same two
    /// sequences finds them (they hold nothing but addresses, which stay).
    fn pair_keep(&mut self) {
        if let Some(p) = self.pair.take() {
            self.pair_idle.push((self.seat, p));
        }
    }
}
