//! Checkpoints of the sequence state and parking in host memory.

use super::*;
mod park;

/// Checkpoint slots per sequence ([`Decoder::checkpoint`]; 66 MB of host memory each).
pub const CKPT_SLOTS: usize = 24;
/// Host memory left free by checkpoints, parked sequences and the host blocks of a tiered cache.
pub(super) const HOST_KEEP: u64 = 4 << 30;

/// One checkpoint: the copies of [`Decoder::ckpt_parts`] and the bookkeeping that goes with them.
pub(super) struct Slot {
    pub(super) len: u32,
    pub(super) h_src: HSrc,
    pub(super) mtp_pos: u32,
    pub(super) buf: Buffer,
}

/// A sequence moved out of the decoder ([`Decoder::park`]). Give it back to [`Decoder::unpark`] or
/// [`Decoder::unpark_drop`]: it owns host memory.
pub struct Parked {
    len: u32,
    /// Per cache: K cells, V cells and pooled keys — handed over: the pooled keys alone.
    kv: Vec<Buffer>,
    /// The sequence was longer than the ring of a tiered cache and took the decoder's host blocks
    /// along instead of a copy of its cells (TODO T5).
    handed: bool,
    /// Those host blocks, as [`Decoder`]'s `hosts`; empty when the decoder already runs on them
    /// again ([`Decoder::park_for`]).
    host: Vec<Buffer>,
    slots: Vec<Slot>,
}

impl Parked {
    /// Positions held.
    pub fn len(&self) -> u32 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }
    /// Whether the sequence holds host blocks of the tiered cache instead of a copy of its cells.
    pub fn handed(&self) -> bool {
        self.handed
    }
    /// Bytes of the host blocks a handed-over sequence holds (whole planes, whatever its length).
    pub fn host_bytes(&self) -> u64 {
        self.host.iter().map(|b| b.size).sum()
    }
    /// Whether the sequence still holds its host blocks (a handed-over one, outside the moment
    /// in which the decoder took them for its return).
    pub(crate) fn holds_host(&self) -> bool {
        !self.host.is_empty()
    }
    pub(crate) fn checkpoints(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.len).collect()
    }
    /// Host bytes held, without the host blocks of a handed-over sequence
    /// ([`Parked::host_bytes`]).
    pub fn bytes(&self) -> u64 {
        self.kv
            .iter()
            .chain(self.slots.iter().map(|s| &s.buf))
            .map(|b| b.size)
            .sum()
    }
}

impl<'g> Decoder<'g> {
    /// All checkpoint buffers on this decoder have the same size, including parked ones.
    pub(crate) fn checkpoint_bytes(&self) -> u64 {
        self.ckpt_parts().iter().map(|p| p.2).sum()
    }

    /// Apply a committed parking plan. The other checkpoints remain resumable.
    pub(crate) fn park_thin(&mut self, p: &mut Parked, drop: &[u32]) {
        let (go, stay): (Vec<Slot>, Vec<Slot>) = std::mem::take(&mut p.slots)
            .into_iter()
            .partition(|s| drop.contains(&s.len));
        debug_assert_eq!(go.len(), drop.len());
        p.slots = stay;
        self.slot_free.extend(go.into_iter().map(|s| s.buf));
        self.trim_free_slots();
    }

    /// (source buffer, offset, bytes) of everything that cannot be cut back to an earlier sequence
    /// length: GDN states + conv windows, the PLE conv history, the final residual (the MTP block's
    /// hidden row of the last position) and the raw-key ring of every attention cache (trunk + MTP).
    /// K/V cells and pooled indexer keys need no copy: what lies beyond the sequence is rewritten
    /// before it is read, and a pooled key is rebuilt from the ring when its block closes.
    pub(super) fn ckpt_parts(&self) -> Vec<(&Buffer, u64, u64)> {
        let sc = &self.scratch.buffer;
        let mut v = vec![
            (&self.states.buffer, 0, self.states.buffer.size),
            (sc, self.ple_win - sc.addr, WIN_BYTES),
            (sc, self.res_final - sc.addr, 8192 * 4),
        ];
        let c = self.cache_layout();
        for b in &self.caches {
            v.push((b, c.ring(), 8 * 128 * 2));
        }
        v
    }

    /// Brings the sequence, `len` positions long, into the form a plain step leaves: the hidden row of
    /// position `len - 1` in the step's final residual and the accepted window columns committed.
    /// Nothing of it then lives in the window or prefill scratch. `mtp_tok` as for
    /// [`Decoder::checkpoint`].
    pub(super) fn settle(&mut self, len: u32, mtp_tok: Option<u32>) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let sc = &self.scratch.buffer;
        let dst = self.res_final - sc.addr;
        match self.h_src {
            HSrc::Zero => assert_eq!(len, 0),
            HSrc::Plain { next } => assert_eq!(len, next, "checkpoint at the sequence end"),
            HSrc::Chunk { next } => {
                assert_eq!(len, next, "checkpoint at the sequence end");
                let pf = self.pf.as_ref().unwrap();
                let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4 - pf.buf.addr;
                self.gpu.once(|r| r.copy(&pf.buf, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next };
            }
            HSrc::Win { pos0, n } => {
                assert_eq!(len, pos0 + n, "checkpoint at the sequence end");
                if let Some(tok) = mtp_tok {
                    self.draft(tok, len, 0)?;
                    self.mtp_pos = len;
                }
                let (sc, ws) = (&self.scratch.buffer, &self.wscratch.buffer);
                let src = self.win_last.1 + (n as u64 - 1) * 8192 * 4 - ws.addr;
                self.gpu.once(|r| r.copy(ws, src, sc, dst, 8192 * 4))?;
                self.h_src = HSrc::Plain { next: len };
            }
            // no hidden row (a chunk without MTP cells): fine as long as nobody drafts
            HSrc::Lost => {}
        }
        self.flush()
    }

    /// Saves the recurrent state of the sequence as it is now (TODO 7.0 / 7.6) in a checkpoint slot
    /// (66 MB of host memory, one GPU copy). `len` = the sequence length, i.e. the position the next step
    /// decodes. [`Decoder::restore`] brings the decoder back to this point however far the sequence has
    /// grown since. At most [`CKPT_SLOTS`] are kept: when they are full, the one whose loss leaves the
    /// smallest gap goes (never the newest).
    ///
    /// Works after a reset, a step, a prefill chunk or an accepted window. The decoder is left in the
    /// form a plain step leaves it in — window columns committed, the hidden row of position `len - 1`
    /// in the step's final residual — which is also what `restore` re-creates, so decoding continues
    /// the same way from here whether or not a restore happened in between. After a window the MTP cache
    /// is one catch-up behind: `mtp_tok` = the token at position `len` if the MTP cache is in use (its
    /// cell is written as a by-product and rewritten by the next draft), `None` if it is not.
    pub fn checkpoint(&mut self, len: u32, mtp_tok: Option<u32>) -> Result<()> {
        self.settle(len, mtp_tok)?;
        let buf = match self.slots.iter().position(|s| s.len == len) {
            Some(i) => self.slots.remove(i).buf,
            None => {
                if self.slots.len() >= CKPT_SLOTS {
                    // the slot whose removal joins the two smallest neighbouring gaps
                    let l = |i: usize| self.slots[i].len;
                    let i = (0..self.slots.len() - 1)
                        .min_by_key(|&i| l(i + 1) - if i == 0 { 0 } else { l(i - 1) })
                        .unwrap();
                    let b = self.slots.remove(i).buf;
                    self.slot_free.push(b);
                }
                match self.slot_free.pop() {
                    Some(b) => b,
                    None => {
                        let n = self.checkpoint_bytes();
                        self.cache_room(n, HOST_KEEP, false)?;
                        self.cache_buffer(n)?
                    }
                }
            }
        };
        let parts = self.ckpt_parts();
        let r = self.gpu.once(|r| {
            let mut o = 0;
            for (b, off, n) in &parts {
                r.copy(b, *off, &buf, o, *n);
                o += n;
            }
        });
        if let Err(e) = r {
            self.slot_free.push(buf);
            return Err(e);
        }
        let s = Slot {
            len,
            h_src: self.h_src,
            mtp_pos: self.mtp_pos,
            buf,
        };
        let at = self.slots.partition_point(|x| x.len < len);
        self.slots.insert(at, s);
        Ok(())
    }

    /// Sequence length of the latest checkpoint at or before `max`, if any.
    pub fn checkpoint_at(&self, max: u32) -> Option<u32> {
        self.slots.iter().rev().map(|s| s.len).find(|&l| l <= max)
    }

    /// Sequence lengths of the checkpoints held, ascending.
    pub fn checkpoints(&self) -> Vec<u32> {
        self.slots.iter().map(|s| s.len).collect()
    }

    /// Drops the checkpoints beyond `len` (with `at`: the one at `len` too): call it when the sequence
    /// leaves the old one at `len`, they are no longer prefixes of it.
    pub fn checkpoint_trim(&mut self, len: u32, at: bool) {
        let keep = self
            .slots
            .partition_point(|s| s.len < len || (!at && s.len == len));
        for s in self.slots.drain(keep..) {
            self.slot_free.push(s.buf);
        }
    }

    /// Drops the checkpoint at `len`, if there is one.
    pub fn checkpoint_drop(&mut self, len: u32) {
        if let Some(i) = self.slots.iter().position(|s| s.len == len) {
            let b = self.slots.remove(i).buf;
            self.slot_free.push(b);
        }
    }

    /// Cuts the sequence back to the checkpoint at `len` ([`Decoder::checkpoint_at`]): the next step
    /// decodes that position, exactly as if the later tokens had never been decoded (pending window
    /// columns are dropped). Checkpoints stay; drop the later ones with [`Decoder::checkpoint_trim`] if
    /// the sequence continues differently.
    pub fn restore(&mut self, len: u32) -> Result<()> {
        let s = self
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// [`Decoder::restore`] from a checkpoint of a sequence that was just parked: the decoder still
    /// holds its cells, so a new sequence that shares the first `len` tokens can start there. (Of a
    /// sequence that was handed over it holds the ring only: the cells below `len` are copied from
    /// the parked host blocks, host → host.)
    pub fn restore_from(&mut self, p: &Parked, len: u32) -> Result<()> {
        let s = p
            .slots
            .iter()
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        if p.handed {
            // the cells went with the parked sequence: the prefix that is kept is copied back
            // (the ring holds the cells it held)
            assert!(
                !p.host.is_empty(),
                "the decoder runs on this sequence's blocks"
            );
            let c = self.cache_layout();
            let n = u64::from(len) * AttnCache::cell_bytes(self.kv_q8);
            self.gpu.once(|r| {
                for (src, dst) in p.host.iter().zip(&self.hosts) {
                    r.copy(src, c.hk(), dst, c.hk(), n);
                    r.copy(src, c.hv(), dst, c.hv(), n);
                }
            })?;
            self.tier_prefix(len);
        }
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    pub(super) fn restore_slot(gpu: &Gpu, parts: &[(&Buffer, u64, u64)], s: &Slot) -> Result<()> {
        gpu.once(|r| {
            let mut o = 0;
            for (b, off, n) in parts {
                r.copy(&s.buf, o, b, *off, *n);
                o += n;
            }
        })
    }
}

#[cfg(test)]
mod switch;
