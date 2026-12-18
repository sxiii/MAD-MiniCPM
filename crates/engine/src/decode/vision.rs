//! Sequences with images (TODO V6): the M-RoPE position of every cell.
//!
//! An image of `nx × ny` embeddings takes `nx · ny` cells but advances the text position by `max(nx, ny)`
//! only, and its cells carry (t, y, x). So in such a sequence the position attention rotates by is not
//! the cell index. The positions live in one table on the card, indexed by cell, that `attn_prep` reads
//! (`MROPE` form); everything else keeps counting in cells.

use super::*;

impl Decoder<'_> {
    /// Whether the decoder was built for sequences with images ([`Decoder::with_vision`]).
    pub fn vision(&self) -> bool {
        self.mpos.is_some()
    }

    /// Sets the positions of the cells from `cell0` on: `pos` for the first `pos.len()` of them, and every
    /// later cell as text continuing at position `next`. Call it before those cells are decoded (and
    /// with `cell0` at a multiple of 4 when cells before it changed: a block's pooled key is rotated by
    /// the position of its first cell). Cells before `cell0` keep what they had.
    pub fn set_positions(&mut self, cell0: u32, pos: &[[u32; 3]], next: u32) {
        let ctx = self.ctx;
        let end = cell0 + pos.len() as u32;
        assert!(end <= ctx && next <= end, "positions beyond the context");
        let (old_end, old_delta) = self.mpos_tail;
        let delta = end - next;
        // SAFETY: the GPU is idle between the decoder's calls
        let b = unsafe {
            self.mpos
                .as_mut()
                .expect("decoder built without vision")
                .bytes_mut()
        };
        let mut put = |cell: u32, p: [u32; 3]| {
            for (a, v) in p.iter().enumerate() {
                b[cell as usize * 16 + 4 * a..][..4].copy_from_slice(&v.to_le_bytes());
            }
        };
        for (i, &p) in pos.iter().enumerate() {
            put(cell0 + i as u32, p);
        }
        // the tail: only what does not already hold `cell - delta`
        let tail_end = if delta != old_delta {
            ctx
        } else {
            old_end.max(end)
        };
        for cell in end..tail_end {
            put(cell, [cell - delta; 3]);
        }
        self.mpos_tail = (end, delta);
    }

    /// The prefill scratch (after [`Decoder::prefill_alloc`]) as scratch for the vision tower
    /// (`Vit::encode_in`), or `None` while it holds state a later call reads.
    ///
    /// Between requests nothing of a sequence lives there — except after a prompt cancelled between two
    /// chunks, where the hidden row the next chunk's MTP cells start from is the last thing the chunk
    /// wrote (`HSrc::Chunk`). Encoding an image over it would change the tokens the retry produces and
    /// nothing would show it: the tower writes the whole scratch, and the row is 32 KiB of it. So the
    /// scratch is lent only when it is idle, and [`Decoder::chunk_row_keep`] is what makes it idle.
    pub fn prefill_scratch(&self) -> Option<&gpu::Buffer> {
        if self.chunk_row_live() {
            return None;
        }
        self.pf.as_ref().map(|p| &p.buf)
    }

    /// Whether the prefill scratch holds state the next call reads (see [`Decoder::prefill_scratch`]):
    /// [`Decoder::chunk_row_keep`] moves it out before the scratch is lent.
    pub fn chunk_row_live(&self) -> bool {
        chunk_row_in_scratch(&self.h_src)
    }

    /// Moves the hidden row of the last prefill chunk out of the prefill scratch into the step's
    /// final residual, where a plain step leaves it (as [`Decoder::checkpoint`] does): the scratch
    /// then holds nothing of the sequence and can be lent, and the sequence goes on as before.
    pub fn chunk_row_keep(&mut self) -> Result<()> {
        if let HSrc::Chunk { next } = self.h_src {
            let pf = self.pf.as_ref().unwrap();
            let sc = &self.scratch.buffer;
            let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4 - pf.buf.addr;
            let dst = self.res_final - sc.addr;
            self.gpu.once(|r| r.copy(&pf.buf, src, sc, dst, 8192 * 4))?;
            self.h_src = HSrc::Plain { next };
        }
        Ok(())
    }
}

/// Whether the hidden row of the last position is still in the prefill scratch. A chunk written with MTP
/// cells leaves its `h_nextn` there and the next chunk starts from it (`HSrc::Chunk`); every other state
/// keeps that row elsewhere (the step's residual, or the window scratch) or has none. One definition,
/// used by [`Decoder::prefill_scratch`], which lends the scratch only while this is false, and by
/// [`Decoder::chunk_row_live`].
fn chunk_row_in_scratch(h: &HSrc) -> bool {
    matches!(h, HSrc::Chunk { .. })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prefill scratch is lent to the vision tower only while nothing of the sequence is in it, and
    /// exactly one state puts something there. `HSrc` says where the hidden row of the last position is;
    /// this is pure, so it is checked without a card — the lending itself needs a decoder, and the card
    /// run that covers it end to end is `session_edge`'s `scratch_handoff`.
    #[test]
    fn only_a_chunk_leaves_its_row_in_the_prefill_scratch() {
        assert!(chunk_row_in_scratch(&HSrc::Chunk { next: 7 }));
        assert!(!chunk_row_in_scratch(&HSrc::Zero));
        assert!(!chunk_row_in_scratch(&HSrc::Plain { next: 7 }));
        assert!(!chunk_row_in_scratch(&HSrc::Win { pos0: 3, n: 2 }));
        assert!(!chunk_row_in_scratch(&HSrc::Lost));
    }
}
