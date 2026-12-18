use super::*;

impl Decoder<'_> {
    pub(in crate::decode) fn other_checkpoint_bytes(&self) -> u64 {
        self.seats
            .iter()
            .flatten()
            .flat_map(|s| &s.slots)
            .map(|s| s.buf.size)
            .sum()
    }

    /// (class, buffer) of what the other resident sequences hold, for [`Decoder::memory_report`].
    pub(in crate::decode) fn seats_rows(&self) -> Vec<(&'static str, &Buffer)> {
        let mut v: Vec<(&'static str, &Buffer)> = Vec::new();
        for s in self.seats.iter().flatten() {
            v.push(("GDN states (other seqs)", &s.states.buffer));
            v.push(("window stores (other seqs)", &s.stores.buffer));
            let n = s.caches.len();
            v.extend(
                s.caches[..n - 1]
                    .iter()
                    .map(|b| ("K/V caches (other seqs)", b)),
            );
            v.push(("MTP K/V cache (other seqs)", &s.caches[n - 1]));
            v.extend(
                s.hosts
                    .iter()
                    .map(|b| ("K/V history (host, other seqs)", b)),
            );
            v.extend(s.slotbufs.iter().map(|b| ("K/V slots (other seqs)", b)));
            v.extend(s.mpos.iter().map(|b| ("image positions (other seqs)", b)));
            v.extend(s.slots.iter().map(|s| ("checkpoints (other seqs)", &s.buf)));
        }
        v.extend(self.homes.iter().map(|b| ("sequence homes", b)));
        v
    }
}
