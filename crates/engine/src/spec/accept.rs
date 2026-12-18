//! The accept rule of a round and its random draws (TODO S4), apart from the decoder so that it can be
//! tested on the CPU.
//!
//! Every window column c samples the token after column c with its own draw; draw c is the c-th next
//! value of the request's generator, read from a copy ([`column_draws`]). The trunk's samples are then
//! compared with the drafts ([`verdict`]), and the generator moves on by the number of produced tokens
//! only ([`commit_draws`]): the draws of rejected columns are handed back, so the produced tokens use the
//! same draws, in the same order, as plain decoding.

use super::*;

/// Outcome of one round.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// Produced tokens: the samples of the columns up to the first one that differs from its draft or
    /// ends the generation, or all `drafts.len() + 1` samples when every draft was confirmed.
    pub taken: Vec<u32>,
    /// Drafts the trunk confirmed (sample equal to the draft), an end-of-generation token included.
    pub confirmed: usize,
    /// The sample that differed from its draft, if one did.
    pub rejected: Option<u32>,
    /// The last produced token ends the generation.
    pub eog: bool,
}

/// Compares the trunk's samples (`samples[c]` = the sample after column c, `drafts.len() + 1` of them)
/// with the drafts.
pub fn verdict(drafts: &[u32], samples: &[u32], eog: &[u32]) -> Verdict {
    assert_eq!(samples.len(), drafts.len() + 1);
    let mut taken = Vec::with_capacity(samples.len());
    for (i, (&d, &tk)) in drafts.iter().zip(samples).enumerate() {
        taken.push(tk);
        if tk != d || eog.contains(&tk) {
            return Verdict {
                taken,
                confirmed: i + (tk == d) as usize,
                rejected: (tk != d).then_some(tk),
                eog: eog.contains(&tk),
            };
        }
    }
    let last = samples[drafts.len()];
    taken.push(last);
    Verdict {
        taken,
        confirmed: drafts.len(),
        rejected: None,
        eog: eog.contains(&last),
    }
}

/// The draws of a window's `cols` columns: the next `cols` values of `rng`, read from a copy (0.0 each
/// without a generator: greedy).
pub fn column_draws(rng: Option<&Mt19937>, cols: usize) -> Vec<f64> {
    let mut ahead = rng.cloned();
    (0..cols)
        .map(|_| ahead.as_mut().map_or(0.0, |r| r.uniform()))
        .collect()
}

/// Moves `rng` on by the `n` draws the produced tokens used.
pub fn commit_draws(rng: Option<&mut Mt19937>, n: usize) {
    if let Some(r) = rng {
        for _ in 0..n {
            r.uniform();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOG: u32 = 99;

    #[test]
    fn end_of_generation_at_each_column() {
        for depth in 1..MAX_COLS {
            let drafts: Vec<u32> = (1..=depth as u32).collect();
            for c in 0..=depth {
                // every draft before column c confirmed, column c samples the end of generation
                let mut samples: Vec<u32> = (1..=depth as u32 + 1).collect();
                samples[c] = EOG;
                let v = verdict(&drafts, &samples, &[EOG]);
                assert_eq!(v.taken, samples[..=c], "depth {depth} column {c}");
                assert!(v.eog);
                assert_eq!(v.confirmed, c);
                assert_eq!(v.rejected, (c < depth).then_some(EOG));
                // the same when the drafter also proposed it: confirmed, and nothing after it
                if c < depth {
                    let mut d = drafts.clone();
                    d[c] = EOG;
                    let v = verdict(&d, &samples, &[EOG]);
                    assert_eq!(
                        (v.taken.len(), v.confirmed, v.rejected, v.eog),
                        (c + 1, c + 1, None, true)
                    );
                }
            }
        }
    }

    #[test]
    fn rejection_at_each_column() {
        for depth in 1..MAX_COLS {
            let drafts: Vec<u32> = (1..=depth as u32).collect();
            let all: Vec<u32> = (1..=depth as u32 + 1).collect();
            let v = verdict(&drafts, &all, &[EOG]);
            assert_eq!(
                (v.taken, v.confirmed, v.rejected, v.eog),
                (all.clone(), depth, None, false)
            );
            for c in 0..depth {
                let mut samples = all.clone();
                samples[c] = 50;
                let v = verdict(&drafts, &samples, &[EOG]);
                assert_eq!(v.taken, samples[..=c]);
                assert_eq!((v.confirmed, v.rejected, v.eog), (c, Some(50), false));
            }
        }
    }

    /// Synthetic target over a small vocabulary: the distribution after a sequence depends on its last
    /// two tokens; token 7 ends the generation.
    fn target(seq: &[u32]) -> [f64; 8] {
        let n = seq.len();
        let (a, b) = (seq[n - 1] as u64, seq[n.saturating_sub(2)] as u64);
        let mut h = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        let mut p = [0f64; 8];
        for (i, x) in p.iter_mut().enumerate() {
            h = h.rotate_left(17).wrapping_mul(0xff51_afd7_ed55_8ccd) ^ i as u64;
            // a peaked distribution, so that drafts are often right, with a small end-of-generation mass
            *x = if i == 7 {
                0.02
            } else {
                ((h >> 40) % 1000) as f64 / 1000.0 + if i as u64 == a % 7 { 3.0 } else { 0.0 }
            };
        }
        let s: f64 = p.iter().sum();
        p.map(|x| x / s)
    }

    fn sample(p: &[f64; 8], rnd: f64) -> u32 {
        let mut acc = 0.0;
        for (i, &x) in p.iter().enumerate() {
            acc += x;
            if rnd < acc {
                return i as u32;
            }
        }
        7
    }

    /// Greedy drafter that agrees with the target's mode most of the time and is wrong otherwise.
    fn draft(seq: &[u32]) -> u32 {
        let p = target(seq);
        let mode = (0..8).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap() as u32;
        if seq.len().is_multiple_of(5) {
            (mode + 1) % 7
        } else {
            mode
        }
    }

    fn plain(seed: u32, n: usize) -> Vec<u32> {
        let mut rng = Mt19937::new(seed);
        let mut seq = vec![3u32];
        while seq.len() - 1 < n && *seq.last().unwrap() != 7 {
            let t = sample(&target(&seq), rng.uniform());
            seq.push(t);
        }
        seq
    }

    fn speculative(seed: u32, n: usize, depth: usize) -> (Vec<u32>, usize, usize) {
        let mut rng = Mt19937::new(seed);
        let mut seq = vec![3u32];
        let (mut rounds, mut confirmed) = (0, 0);
        while seq.len() - 1 < n && *seq.last().unwrap() != 7 {
            let depth = depth.min(n - (seq.len() - 1) - 1);
            let mut drafts = Vec::new();
            let mut ctx = seq.clone();
            for _ in 0..depth {
                let d = draft(&ctx);
                drafts.push(d);
                ctx.push(d);
            }
            let draws = column_draws(Some(&rng), depth + 1);
            let samples: Vec<u32> = (0..=depth)
                .map(|c| {
                    let mut s = seq.clone();
                    s.extend(&drafts[..c]);
                    sample(&target(&s), draws[c])
                })
                .collect();
            let v = verdict(&drafts, &samples, &[7]);
            commit_draws(Some(&mut rng), v.taken.len());
            seq.extend(&v.taken);
            rounds += 1;
            confirmed += v.confirmed;
        }
        (seq, rounds, confirmed)
    }

    /// TODO S4: speculation with "sample the target with the request's draws and compare" produces
    /// exactly the plain sampled sequence, for every seed and depth, wrong drafts included.
    #[test]
    fn sampled_speculation_equals_plain_sampling() {
        let (mut rounds, mut confirmed, mut produced) = (0, 0, 0);
        for seed in 1..=200 {
            let want = plain(seed, 64);
            for depth in 1..MAX_COLS {
                let (got, r, c) = speculative(seed, 64, depth);
                assert_eq!(got, want, "seed {seed} depth {depth}");
                rounds += r;
                confirmed += c;
                produced += got.len() - 1;
            }
        }
        // the drafts were neither all right nor all wrong
        assert!(
            confirmed > rounds / 4 && produced > rounds,
            "{confirmed} confirmed in {rounds} rounds"
        );
    }
}
