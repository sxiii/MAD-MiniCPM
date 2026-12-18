//! The chunk's tensor trace and the shared block-selection modes (TODO F20).

use std::collections::{BTreeMap, HashMap};

/// Optional capture of intermediate tensors under llama.cpp's graph names (`<name>-<layer>#<occurrence>`),
/// in ggml element order for the chunk.
#[derive(Default)]
pub struct Trace {
    pub on: bool,
    /// If non-empty, only these base names (without `#occ`) are stored.
    pub only: Vec<String>,
    pub map: BTreeMap<String, Vec<f32>>,
    /// Keys of `map` in the order they were produced.
    pub order: Vec<String>,
    /// Teacher forcing: after a traced tensor with one of these keys is produced, the computation continues
    /// from the given value instead (only wired for the residual: `hc_combine-N#0`, `l_last-N#0`).
    pub force: BTreeMap<String, Vec<f32>>,
    /// Stop after this layer (for captures of one early layer; the logits and `h_nextn` are then not the
    /// model's).
    pub last_layer: Option<usize>,
    /// TODO DF: per layer listed here, its input rows of the last chunk ([`crate::dflash::stream_mean`]).
    pub taps: BTreeMap<usize, Vec<f32>>,
    /// TODO F20: attention reads this shared selection instead of each query's own top-k.
    pub sel: Option<SelShare>,
    /// TODO F20: with the exact selection applied, per query that selects what each of these would have
    /// changed: `sel_stat_<name>-<layer>` = (exact blocks missing, blocks added, attention weight of the
    /// missing blocks' cells as the mean over the heads) per token.
    pub sel_stats: Vec<SelShare>,
    occ: HashMap<String, usize>,
}

impl Trace {
    pub fn all() -> Trace {
        Trace {
            on: true,
            ..Default::default()
        }
    }
    pub fn off() -> Trace {
        Trace::default()
    }
    pub fn reset_occurrences(&mut self) {
        self.occ.clear();
    }
    pub fn put(&mut self, name: &str, data: &[f32]) {
        if !self.on {
            return;
        }
        let o = self.occ.entry(name.to_string()).or_insert(0);
        let key = format!("{name}#{o}");
        *o += 1;
        if self.only.is_empty() || self.only.iter().any(|n| n == name) {
            self.order.push(key.clone());
            self.map.insert(key, data.to_vec());
        }
    }
    pub fn forced(&self, name: &str, il: usize) -> Option<&Vec<f32>> {
        if self.force.is_empty() {
            return None;
        }
        self.force.get(&format!("{name}-{il}#0"))
    }
    pub fn put_l(&mut self, name: &str, il: usize, data: &[f32]) {
        if self.on {
            self.put(&format!("{name}-{il}"), data);
        }
    }
}

/// How a round of prefill queries shares one block selection (TODO F20).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelMode {
    /// The top-k of the round's last query.
    Last,
    /// Every block some query of the round selects.
    Union,
    /// The top-k of the scores summed over the round's queries.
    Sum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelShare {
    /// Positions per round; rounds start at multiples of it.
    pub round: usize,
    pub mode: SelMode,
}

impl SelShare {
    pub fn name(&self) -> String {
        format!("{:?}{}", self.mode, self.round).to_lowercase()
    }
}
