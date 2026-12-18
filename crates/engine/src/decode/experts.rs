//! Expert-overlap telemetry of the verify window (TODO B5).
//!
//! The window's routed expert kernels read every expert once for all columns that picked it (shared
//! unpack, a316a66). How much that saves depends on how many of the 8 · cols slots of a layer name the
//! same expert. With the log on, every Nth window runs a second recording of the same commands that
//! also copies each layer's `ids` (u32[cols][8], written by the router and overwritten by the next
//! layer) into a host buffer; the other windows run the unchanged commands. The copies change no result.

use super::*;

/// Bytes of the log buffer: [layer][column][8] u32.
const LOG_BYTES: u64 = (N_LAYER * MAX_COLS * 8 * 4) as u64;

/// State of the log ([`Decoder::set_expert_log`]).
pub(super) struct ExpertLog<'g> {
    /// Host memory (GTT), [`LOG_BYTES`].
    buf: Buffer,
    every: u32,
    /// Windows with a sampler run since the log was switched on.
    n: u64,
    /// Window commands with the copies, for 1..=4 columns, recorded on first use.
    cmd: [Option<(Commands<'g>, u64)>; MAX_COLS],
    last: Option<ExpertIds>,
    /// Heat counts when [`Decoder::set_expert_heat`] is on; `None` = off.
    heat: Option<Heat>,
}

/// How often each routed expert was picked, per trunk layer, over the sampled windows
/// ([`Decoder::set_expert_heat`]). A profile of the routing, not of one request: what an expert
/// cache or a host-expert choice would want to know (the PolyStrata `expert_heat` idea).
#[derive(Clone, Debug)]
pub struct Heat {
    /// [layer][expert] picks; every layer routes over 256 experts.
    pub counts: Vec<[u64; 256]>,
    /// Sampled windows behind the counts.
    pub windows: u64,
}

impl Heat {
    pub fn new(n_layer: usize) -> Heat {
        Heat {
            counts: vec![[0u64; 256]; n_layer],
            windows: 0,
        }
    }

    /// Books one sampled window's picks.
    pub fn add(&mut self, ids: &ExpertIds) {
        self.windows += 1;
        let per = 8 * ids.cols as usize;
        for (il, row) in self.counts.iter_mut().enumerate() {
            for &e in &ids.ids[il * per..(il + 1) * per] {
                row[e as usize] += 1;
            }
        }
    }

    /// The layer's experts, most picked first; ties keep the expert order.
    pub fn rank(&self, il: usize) -> Vec<(u32, u64)> {
        let mut v: Vec<(u32, u64)> = self.counts[il]
            .iter()
            .enumerate()
            .map(|(e, &n)| (e as u32, n))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        v
    }
}

/// The routed experts of one sampled window.
#[derive(Clone, Debug)]
pub struct ExpertIds {
    pub cols: u32,
    /// [layer][column][8], in router order.
    pub ids: Vec<u32>,
}

impl<'g> ExpertLog<'g> {
    /// The recorded logging command for `cols` columns ([`Decoder::elog_cmd`] first).
    pub(super) fn cmd_for(&self, cols: usize) -> &(Commands<'g>, u64) {
        self.cmd[cols - 1].as_ref().unwrap()
    }
}

impl ExpertIds {
    /// Distinct experts per layer over the window's columns (8 ..= 8 · cols).
    pub fn distinct(&self) -> [u8; N_LAYER] {
        let mut d = [0u8; N_LAYER];
        let per = 8 * self.cols as usize;
        for (il, n) in d.iter_mut().enumerate() {
            let mut seen = [0u64; 4];
            for &e in &self.ids[il * per..(il + 1) * per] {
                seen[(e / 64) as usize] |= 1 << (e % 64);
            }
            *n = seen.iter().map(|w| w.count_ones()).sum::<u32>() as u8;
        }
        d
    }
}

impl<'g> Decoder<'g> {
    /// Expert telemetry (TODO B5): from now on every `every`-th window with a sampler (counting from
    /// the next one) records the routed experts of each layer, read with
    /// [`Decoder::take_expert_ids`]. 0 = off. Quiet windows (prompt) are never sampled.
    pub fn set_expert_log(&mut self, every: u32) -> Result<()> {
        if every == 0 {
            if let Some(l) = self.elog.take() {
                drop(l.cmd);
                self.gpu.free(l.buf);
            }
            return Ok(());
        }
        match &mut self.elog {
            Some(l) => {
                l.every = every;
                l.n = 0;
            }
            None => {
                self.elog = Some(ExpertLog {
                    buf: self.gpu.buffer(Heap::Host, LOG_BYTES)?,
                    every,
                    n: 0,
                    cmd: [None, None, None, None],
                    last: None,
                    heat: None,
                })
            }
        }
        Ok(())
    }

    /// The experts of the last sampled window, if one ran since the last call. With the heat on
    /// ([`Decoder::set_expert_heat`]), the window's picks are booked into it first.
    pub fn take_expert_ids(&mut self) -> Option<ExpertIds> {
        let l = self.elog.as_mut()?;
        let ids = l.last.take()?;
        if let Some(h) = &mut l.heat {
            h.add(&ids);
        }
        Some(ids)
    }

    /// Expert-heat counts (the PolyStrata profile idea, host-side): book the experts of every
    /// sampled window into [`Decoder::expert_heat`]. Needs the log on
    /// ([`Decoder::set_expert_log`]) — with no log there is nothing to sample; `false` drops the
    /// counts. The sampling makes the counts an unbiased picture of the routing at a fraction of
    /// the log's overhead.
    pub fn set_expert_heat(&mut self, on: bool) {
        if let Some(l) = &mut self.elog {
            l.heat = if on { Some(Heat::new(N_LAYER)) } else { None };
        }
    }

    /// A snapshot of the heat counts, if on.
    pub fn expert_heat(&self) -> Option<Heat> {
        self.elog.as_ref().and_then(|l| l.heat.clone())
    }

    /// Host bytes of the expert log (0 when off).
    pub(super) fn elog_bytes(&self) -> u64 {
        self.elog.as_ref().map_or(0, |l| l.buf.size)
    }

    /// Bytes of one routed expert (gate + up + down) per layer: what a window reads per distinct
    /// expert.
    pub fn expert_bytes(&self) -> [u64; N_LAYER] {
        std::array::from_fn(|il| {
            let m = &self.layers[il].moe;
            m.gate.stride + m.up.stride + m.down.stride
        })
    }

    /// The log's buffer and offset of layer `il` when the window being recorded logs, for
    /// [`Decoder::record_window`].
    pub(super) fn elog_dst(&self, il: usize) -> Option<(&Buffer, u64)> {
        self.elog
            .as_ref()
            .map(|l| (&l.buf, (il * MAX_COLS * 8 * 4) as u64))
    }

    /// Whether the next window with a sampler is sampled; counts it.
    pub(super) fn elog_tick(&mut self) -> bool {
        let Some(l) = self.elog.as_mut() else {
            return false;
        };
        let hit = l.n % l.every as u64 == 0;
        l.n += 1;
        hit
    }

    /// Records the logging window command for `cols` columns unless it exists.
    pub(super) fn elog_cmd(&mut self, cols: usize) -> Result<()> {
        if self.elog.as_ref().unwrap().cmd[cols - 1].is_none() {
            let c = self.record_window(cols as u32, false, true, None)?;
            self.elog.as_mut().unwrap().cmd[cols - 1] = Some(c);
        }
        Ok(())
    }

    /// After a logging window ran: reads the ids into [`ExpertLog::last`].
    pub(super) fn elog_read(&mut self, cols: usize) {
        let l = self.elog.as_mut().unwrap();
        let p = l.buf.mapped().expect("host-mapped log");
        let mut ids = Vec::with_capacity(N_LAYER * cols * 8);
        for il in 0..N_LAYER {
            // SAFETY: the run waited for completion and ended with a host barrier; the buffer is
            // host-coherent and LOG_BYTES long.
            let s = unsafe {
                std::slice::from_raw_parts(p.add(il * MAX_COLS * 8 * 4) as *const u32, cols * 8)
            };
            // the router picks 8 distinct experts per column: anything else means the copy read the
            // wrong bytes
            for c in s.chunks_exact(8) {
                assert!(
                    c.iter().all(|&e| e < 256),
                    "expert log: layer {il} ids {c:?}"
                );
                let mut v = c.to_vec();
                v.sort_unstable();
                v.dedup();
                assert_eq!(v.len(), 8, "expert log: layer {il} ids {c:?}");
            }
            ids.extend_from_slice(s);
        }
        l.last = Some(ExpertIds {
            cols: cols as u32,
            ids,
        });
    }

    /// Drops the logging commands (re-recorded on next use).
    pub(super) fn elog_clear_cmds(&mut self) {
        if let Some(l) = self.elog.as_mut() {
            l.cmd = [None, None, None, None];
        }
    }

    pub(super) fn elog_destroy(&mut self) {
        let _ = self.set_expert_log(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_counts() {
        // two columns: layer 0 the same 8 experts twice, layer 1 disjoint, the rest 4 shared
        let mut ids = Vec::new();
        for il in 0..N_LAYER {
            let a: Vec<u32> = (0..8).collect();
            let b: Vec<u32> = match il {
                0 => (0..8).rev().collect(),
                1 => (248..256).collect(),
                _ => (4..12).collect(),
            };
            ids.extend(a);
            ids.extend(b);
        }
        let d = ExpertIds { cols: 2, ids }.distinct();
        assert_eq!(d[0], 8);
        assert_eq!(d[1], 16);
        assert!(d[2..].iter().all(|&n| n == 12));
    }

    #[test]
    fn heat_books_picks_and_ranks() {
        let mut ids = Vec::new();
        for il in 0..N_LAYER {
            // layer 0 always picks expert 7, layer 1 the top band once each, the rest expert 5
            let a: Vec<u32> = match il {
                0 => vec![7; 8],
                1 => (248..256).collect(),
                _ => vec![5; 8],
            };
            ids.extend(a);
        }
        let e = ExpertIds { cols: 1, ids };
        let mut h = Heat::new(N_LAYER);
        h.add(&e);
        h.add(&e);
        assert_eq!(h.windows, 2);
        assert_eq!(h.counts[0][7], 16);
        assert_eq!(h.counts[0][6], 0);
        assert_eq!(h.counts[1][255], 2);
        assert_eq!(h.counts[2][5], 16);
        let r0 = h.rank(0);
        assert_eq!(r0[0], (7, 16));
        assert!(r0.windows(2).all(|w| w[0].1 >= w[1].1));
        // ties keep the expert order
        assert_eq!(h.rank(1)[0], (248, 2));
    }
}
