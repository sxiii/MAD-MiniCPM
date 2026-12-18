//! The DFlash2 selector's lattice of one block and its greedy walk.

use crate::dump;

/// The selector's output for one block: candidates and pair scores of rows 1 .. rows.
#[derive(Debug, Clone)]
pub struct Lattice {
    pub top_k: usize,
    pub anchor: u32,
    /// `(rows - 1) × top_k` candidate tokens, best logit first.
    pub cand: Vec<u32>,
    /// `(rows - 1) × top_k × top_k`: `score[(i - 1)][pred][succ]`; row 1 has the anchor as its only
    /// predecessor, repeated over `pred`.
    pub score: Vec<f32>,
}

/// One proposal of the greedy walk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposal {
    pub token: u32,
    /// `softmax(scores)` at the chosen successor, over the 16 candidates of the row.
    pub p: f32,
}

impl Lattice {
    pub fn rows(&self) -> usize {
        self.cand.len() / self.top_k
    }
    /// Score of `succ` at row `i` (1-based block row) after `pred` of row `i - 1`.
    pub fn row_scores(&self, i: usize, pred: usize) -> &[f32] {
        let k = self.top_k;
        let o = ((i - 1) * k + pred) * k;
        &self.score[o..o + k]
    }
    /// The driver's greedy walk: per row the best successor of the previous row's choice.
    pub fn walk(&self) -> Vec<Proposal> {
        let k = self.top_k;
        let mut pred = 0;
        (1..=self.rows())
            .map(|i| {
                let s = self.row_scores(i, pred);
                pred = dump::argmax(s);
                let sum: f32 = s.iter().map(|&v| (v - s[pred]).exp()).sum();
                Proposal {
                    token: self.cand[(i - 1) * k + pred],
                    p: 1.0 / sum,
                }
            })
            .collect()
    }
}
