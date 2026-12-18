//! TODO 9.1b: compares the logits of any two systems on the scored sets of `refs/q91b` (no GPU).
//!
//! Systems (directories with `logits.bin` + `from` under `refs/q91b/<corpus>/`): `lcpu` / `lvk` = llama.cpp
//! CPU (F16 K/V) / Vulkan (Q8_0 K/V, the deployed route), `eq8.<set>` / `ef16.<set>` = the engine in the
//! serving configuration / on the F16 cache (`--test prefill vs_llama_dump`), `oracle` = the float
//! reference (`reference` example `logits`), where it was computed.
//!
//!   cargo run -p engine --release --example q91b -- [--worst N] [--pairs a:b,c:d]
//!
//!   cargo run -p engine --release --example q91b -- --gate eq8
//!
//! `--gate LABEL` requires all seven complete sets and the tokenizer. It checks
//! 9.1b against the frozen CPU and Vulkan references and reports the historical
//! CPU comparison alongside it. Set Q91B_ROOT to relocate the corpus.
//!
//! Per set and pair "a vs b": mean and worst KL(a ‖ b), top-1 agreement, the largest top-2 margin of a at a
//! position where the two disagree, and the mean NLL of the true next token under both with the paired
//! difference b − a ± its standard error. `--worst N` lists the N positions of the largest KL of the first
//! pair that has the engine, with what every system predicts there.
//! `--flips` (TODO F17) adds one table per pair: top-1 flips by a's top-2 margin (< 0.5, 0.5–1, 1–2, > 2
//! logits; a flip at a small margin is a near-tie, one at a large margin changes what is generated), each
//! with the positions a has at that margin, worst KL and Δ NLL, per set and pooled over the scored positions.
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[path = "q91b/gate.rs"]
mod gate;

pub fn root() -> PathBuf {
    std::env::var_os("Q91B_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../refs/q91b"))
}

struct Sys {
    f: std::fs::File,
    from: usize,
    count: usize,
    vocab: usize,
}

fn open(dir: &Path) -> Option<Sys> {
    let f = std::fs::File::open(dir.join("logits.bin")).ok()?;
    let from: usize = std::fs::read_to_string(dir.join("from"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let mut h = [0u8; 48];
    f.read_exact_at(&mut h, 0).ok()?;
    assert_eq!(&h[..4], b"TDMP");
    assert_eq!(
        u32::from_le_bytes(h[8..12].try_into().unwrap()),
        0,
        "expected F32 logits"
    );
    assert_eq!(
        u32::from_le_bytes(h[12..16].try_into().unwrap()),
        4,
        "expected 4-byte logits"
    );
    let ne = |i: usize| i64::from_le_bytes(h[16 + 8 * i..24 + 8 * i].try_into().unwrap()) as usize;
    Some(Sys {
        f,
        from,
        count: ne(1),
        vocab: ne(0),
    })
}

impl Sys {
    fn covers(&self, first: usize, count: usize) -> bool {
        first
            .checked_sub(self.from)
            .is_some_and(|offset| offset <= self.count && count <= self.count - offset)
    }
    fn logits(&self, pos: usize) -> Vec<f32> {
        let mut b = vec![0u8; self.vocab * 4];
        self.f
            .read_exact_at(&mut b, 48 + ((pos - self.from) * self.vocab * 4) as u64)
            .unwrap();
        b.chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    }
}

/// log-probabilities, argmax, top-2 margin in logits
fn stats(l: &[f32]) -> (Vec<f64>, usize, f64) {
    assert!(l.iter().all(|v| v.is_finite()), "non-finite logits");
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    let lp: Vec<f64> = l.iter().map(|&v| v as f64 - z).collect();
    let a = (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j])).unwrap();
    let b = (0..l.len())
        .filter(|&i| i != a)
        .map(|i| l[i])
        .fold(f32::MIN, f32::max);
    (lp, a, (l[a] - b) as f64)
}

#[derive(Clone, Copy)]
struct Row {
    kl: f64,
    same: bool,
    margin: f64,
    nll_a: f64,
    nll_b: f64,
}

#[derive(Default, Clone)]
struct Agg {
    rows: Vec<(usize, Row)>,
}

impl Agg {
    /// `--flips`: n | flips / positions per margin bin of a | worst KL | Δ NLL ± SE.
    fn flips(&self) -> String {
        const EDGES: [f64; 5] = [0.0, 0.5, 1.0, 2.0, f64::INFINITY];
        let n = self.rows.len() as f64;
        let bins: Vec<String> = EDGES
            .windows(2)
            .map(|e| {
                let at = self
                    .rows
                    .iter()
                    .filter(|(_, r)| r.margin >= e[0] && r.margin < e[1]);
                let (flip, all) = at.fold((0, 0), |a, (_, r)| (a.0 + !r.same as usize, a.1 + 1));
                format!("{flip:4} / {all:<5}")
            })
            .collect();
        let flips = self.rows.iter().filter(|(_, r)| !r.same).count();
        let worst = self.rows.iter().map(|(_, r)| r.kl).fold(0f64, f64::max);
        let (d, se) = self.nll_shift();
        format!(
            "{:5} | {flips:4} ({:4.2} %) | {} | {worst:5.2} | {d:+.4} ± {:.4}",
            self.rows.len(),
            100.0 * flips as f64 / n,
            bins.join(" | "),
            se
        )
    }
    fn line(&self) -> String {
        let n = self.rows.len() as f64;
        let mean = |f: &dyn Fn(&Row) -> f64| self.rows.iter().map(|(_, r)| f(r)).sum::<f64>() / n;
        let kl = mean(&|r| r.kl);
        let (wp, wk) = self
            .rows
            .iter()
            .map(|(p, r)| (*p, r.kl))
            .fold((0, 0f64), |a, b| if b.1 > a.1 { b } else { a });
        let same = self.rows.iter().filter(|(_, r)| r.same).count();
        let flip = self
            .rows
            .iter()
            .filter(|(_, r)| !r.same)
            .map(|(_, r)| r.margin)
            .fold(0f64, f64::max);
        let (na, nb) = (mean(&|r| r.nll_a), mean(&|r| r.nll_b));
        let (d, se) = self.nll_shift();
        format!(
            "{:5} | {kl:.2e} | {wk:5.2} @{wp:<5} | {:5.1} % | {flip:5.2} | {na:.4} | {nb:.4} | {d:+.4} ± {:.4}",
            self.rows.len(),
            100.0 * same as f64 / n,
            se
        )
    }
}

#[cfg(not(test))]
fn main() {
    compare(&std::env::args().skip(1).collect::<Vec<_>>());
}

pub fn compare(a: &[String]) {
    let arg = |k: &str| a.iter().position(|x| x == k).map(|i| a[i + 1].clone());
    let worst: usize = arg("--worst").map_or(0, |v| v.parse().unwrap());
    let flips = a.iter().any(|x| x == "--flips");
    let mut per_set: Vec<(String, String, Agg)> = Vec::new();
    let root = root();
    let gate = arg("--gate");
    if let Some(label) = &gate {
        assert!(
            label.starts_with('e')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "expected an engine label"
        );
        assert!(
            arg("--pairs").is_none() && arg("--at").is_none(),
            "--gate uses all reference pairs and sets"
        );
    }
    let default_pairs =
        "lcpu:lvk,lvk:eq8,lvk:ef16,lcpu:eq8,ef16:eq8,oracle:lcpu,oracle:lvk,oracle:eq8,oracle:ef16";
    let pairs: Vec<(String, String)> = gate
        .as_ref()
        .map(|label| format!("lcpu:lvk,lvk:{label},lcpu:{label}"))
        .or_else(|| arg("--pairs"))
        .unwrap_or_else(|| default_pairs.into())
        .split(',')
        .map(|p| {
            let (x, y) = p.split_once(':').unwrap();
            (x.to_string(), y.to_string())
        })
        .collect();
    let mp = gguf::locate::model_path();
    let tok = model::gguf::Model::open(&mp)
        .ok()
        .and_then(|m| tokenizer::Tokenizer::from_gguf(&m).ok());
    let show = |ids: &[u32]| -> String {
        tok.as_ref().map_or(format!("{ids:?}"), |t| {
            format!("{:?}", String::from_utf8_lossy(&t.decode(ids)))
        })
    };
    let manifest = std::fs::read_to_string(root.join("sets.txt")).expect("refs/q91b/sets.txt");
    if gate.is_some() {
        assert!(
            tok.is_some(),
            "9.1b requires the model tokenizer to select assistant turns"
        );
        assert_eq!(
            manifest.lines().collect::<Vec<_>>(),
            gate::SETS,
            "incomplete or changed 9.1b manifest"
        );
    }
    let sets: Vec<(String, String, usize, usize)> = manifest
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (
                f[0].into(),
                f[1].into(),
                f[2].parse().unwrap(),
                f[3].parse().unwrap(),
            )
        })
        .collect();
    // --at SET:POS,POS --sys a,b,c: what each system predicts at these positions (KL against the first)
    if let Some(at) = arg("--at") {
        let (set, poss) = at.split_once(':').unwrap();
        let (name, corpus, _, _) = sets.iter().find(|s| s.0 == set).expect("set");
        let ids: Vec<u32> = std::fs::read_to_string(root.join(format!("{corpus}.tok")))
            .unwrap()
            .trim()
            .split(',')
            .map(|t| t.parse().unwrap())
            .collect();
        let names: Vec<String> = arg("--sys")
            .unwrap()
            .split(',')
            .map(str::to_string)
            .collect();
        for pos in poss.split(',').map(|p| p.parse::<usize>().unwrap()) {
            println!(
                "{set} position {pos}: context {} → true next {}",
                show(&ids[pos.saturating_sub(12)..=pos]),
                show(&ids[pos + 1..pos + 2])
            );
            let mut base: Option<Vec<f64>> = None;
            for s in &names {
                let dir = if s.starts_with('e') {
                    root.join(corpus).join(format!("{s}.{name}"))
                } else {
                    root.join(corpus).join(s)
                };
                let Some(x) = open(&dir).filter(|x| x.covers(pos, 1)) else {
                    println!("  {s:14} (not there)");
                    continue;
                };
                let (lp, _, _) = stats(&x.logits(pos));
                let b = base.get_or_insert_with(|| lp.clone());
                let kl: f64 = b
                    .iter()
                    .zip(&lp)
                    .filter(|(x, _)| **x > -60.0)
                    .map(|(x, y)| x.exp() * (x - y))
                    .sum();
                let mut top: Vec<usize> = (0..lp.len()).collect();
                top.sort_by(|&i, &j| lp[j].total_cmp(&lp[i]));
                let t: Vec<String> = top[..3]
                    .iter()
                    .map(|&i| format!("{} {:.3}", show(&[i as u32]), lp[i].exp()))
                    .collect();
                println!(
                    "  {s:14} p(true) {:.3}  KL {kl:.3} | {}",
                    lp[ids[pos + 1] as usize].exp(),
                    t.join(", ")
                );
            }
        }
        return;
    }
    println!(
        "set | pair (a vs b) | n | mean KL | worst KL @pos | top-1 = | flip margin | NLL a | NLL b | Δ NLL (b − a) ± SE"
    );
    let mut all: BTreeMap<String, Agg> = BTreeMap::new();
    let mut other: BTreeMap<String, Agg> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    // target positions inside assistant turns of a chat-formatted corpus (empty for plain text)
    let special = |t: &str| tok.as_ref().and_then(|k| k.token_id(t));
    let (im_start, im_end) = (special("<|im_start|>"), special("<|im_end|>"));
    let role = tok.as_ref().map(|k| k.encode("assistant", false));
    let assistant_targets = |ids: &[u32]| -> Vec<bool> {
        let mut m = vec![false; ids.len()];
        let (Some(s), Some(e), Some(r)) = (im_start, im_end, role.as_ref()) else {
            return m;
        };
        let mut i = 0;
        while i < ids.len() {
            if ids[i] == s && ids[i + 1..].starts_with(r) {
                // header = <|im_start|> assistant \n; the turn's text and its <|im_end|> are targets
                let mut j = i + 1 + r.len() + 1;
                while j < ids.len() {
                    m[j] = true;
                    if ids[j] == e {
                        break;
                    }
                    j += 1;
                }
                i = j;
            }
            i += 1;
        }
        m
    };
    for (name, corpus, first, count) in &sets {
        let ids: Vec<u32> = std::fs::read_to_string(root.join(format!("{corpus}.tok")))
            .unwrap()
            .trim()
            .split(',')
            .map(|t| t.parse().unwrap())
            .collect();
        let sys = |s: &str| -> Option<Sys> {
            let dir = if s.starts_with('e') {
                root.join(corpus).join(format!("{s}.{name}"))
            } else {
                root.join(corpus).join(s)
            };
            open(&dir).filter(|x| x.covers(*first, 1))
        };
        let mut listed = false;
        for (pa, pb) in &pairs {
            let (Some(sa), Some(sb)) = (sys(pa), sys(pb)) else {
                assert!(gate.is_none(), "missing {name} logits for {pa} vs {pb}");
                continue;
            };
            if gate.is_some() {
                for sys in [&sa, &sb] {
                    assert_eq!(sys.vocab, 248320, "wrong vocabulary for {name}");
                    assert!(sys.covers(*first, *count), "incomplete {name} logits");
                }
            }
            // the range both hold (the oracle is computed for a part of a set only)
            let end = (first + count)
                .min(sa.from + sa.count)
                .min(sb.from + sb.count);
            let rows: Vec<(usize, Row)> = (*first..end)
                .into_par_iter()
                .map(|pos| {
                    let (la, aa, margin) = stats(&sa.logits(pos));
                    let (lb, ab, _) = stats(&sb.logits(pos));
                    let kl: f64 = la
                        .iter()
                        .zip(&lb)
                        .filter(|(x, _)| **x > -60.0)
                        .map(|(x, y)| x.exp() * (x - y))
                        .sum();
                    let next = ids[pos + 1] as usize;
                    (
                        pos,
                        Row {
                            kl,
                            same: aa == ab,
                            margin,
                            nll_a: -la[next],
                            nll_b: -lb[next],
                        },
                    )
                })
                .collect();
            let agg = Agg { rows };
            let key = format!("{pa} vs {pb}");
            let part = if end < first + count {
                format!(" (to {})", end - 1)
            } else {
                String::new()
            };
            if !order.contains(&key) {
                order.push(key.clone());
            }
            // A chat model is trained on its own turns only: what it predicts inside system, user and
            // tool turns is untrained and amplifies every rounding difference. Those positions are
            // reported apart and kept out of the pooled rows.
            let asst = assistant_targets(&ids);
            if asst.iter().any(|&x| x) {
                let (inside, outside): (Vec<_>, Vec<_>) =
                    agg.rows.iter().cloned().partition(|(p, _)| asst[p + 1]);
                println!(
                    "{name}{part} [assistant turns] | {key} | {}",
                    Agg {
                        rows: inside.clone()
                    }
                    .line()
                );
                println!(
                    "{name}{part} [other turns] | {key} | {}",
                    Agg {
                        rows: outside.clone()
                    }
                    .line()
                );
                per_set.push((
                    key.clone(),
                    format!("{name}{part} [assistant turns]"),
                    Agg {
                        rows: inside.clone(),
                    },
                ));
                all.entry(key.clone()).or_default().rows.extend(inside);
                other.entry(key).or_default().rows.extend(outside);
            } else {
                println!("{name}{part} | {key} | {}", agg.line());
                per_set.push((key.clone(), format!("{name}{part}"), agg.clone()));
                all.entry(key).or_default().rows.extend(agg.rows.clone());
            }
            if worst > 0 && !listed && (pa.starts_with('e') || pb.starts_with('e')) {
                listed = true;
                let mut r = agg.rows.clone();
                r.sort_by(|x, y| y.1.kl.total_cmp(&x.1.kl));
                for (pos, row) in r.iter().take(worst) {
                    println!(
                        "    worst of {pa} vs {pb}: position {pos}, KL {:.3}, a's margin {:.2}; context {} → true next {}",
                        row.kl,
                        row.margin,
                        show(&ids[pos.saturating_sub(12)..=*pos]),
                        show(&ids[pos + 1..pos + 2])
                    );
                    for s in ["oracle", "lcpu", "lvk", "ef16", "eq8"] {
                        let Some(x) = sys(s).filter(|x| x.covers(*pos, 1)) else {
                            continue;
                        };
                        let (lp, _, _) = stats(&x.logits(*pos));
                        let mut top: Vec<usize> = (0..lp.len()).collect();
                        top.sort_by(|&i, &j| lp[j].total_cmp(&lp[i]));
                        let t: Vec<String> = top[..4]
                            .iter()
                            .map(|&i| format!("{} {:.3}", show(&[i as u32]), lp[i].exp()))
                            .collect();
                        println!(
                            "      {s:6} p(true) {:.3} | {}",
                            lp[ids[pos + 1] as usize].exp(),
                            t.join(", ")
                        );
                    }
                }
            }
        }
    }
    println!();
    for key in &order {
        println!(
            "ALL (plain text + assistant turns) | {key} | {}",
            all[key].line()
        );
    }
    for key in &order {
        if let Some(o) = other.get(key) {
            println!("ALL (other turns) | {key} | {}", o.line());
        }
    }
    if let Some(label) = gate {
        let key = format!("lvk vs {label}");
        gate::check(
            &label,
            &per_set,
            all.get(&key).expect("missing engine logits"),
        );
    }
    if flips {
        for key in &order {
            println!(
                "\nflips of {key} (b's top-1 differs from a's), by a's top-2 margin in logits"
            );
            println!(
                "set | n | flips | < 0.5: flips / positions | 0.5–1 | 1–2 | > 2 | worst KL | Δ NLL (b − a) ± SE"
            );
            for (_, set, agg) in per_set.iter().filter(|(k, _, _)| k == key) {
                println!("{set} | {}", agg.flips());
            }
            println!("ALL (plain text + assistant turns) | {}", all[key].flips());
        }
    }
}
