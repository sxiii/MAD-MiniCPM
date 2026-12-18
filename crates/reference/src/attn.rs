//! Full-attention layer with the sparse block indexer.

use super::*;

impl Reference<'_> {
    /// Full-attention layer with the sparse block indexer (section 6). `pos` holds the M-RoPE position of
    /// every cell of the sequence including this chunk's, which are its last `x.len() / 2048`.
    pub(crate) fn attn(
        &self,
        cache: &mut AttnCache,
        a: &Attn,
        il: usize,
        pos: &[[u32; 3]],
        x: &[f32],
        tr: &mut Trace,
    ) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let t_n = x.len() / D;
        let pos0 = pos.len() - t_n;
        let eps = self.eps();
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let (ih, ihd) = (c.idx_heads, c.idx_head_dim);
        let base = c.rope_freq_base as f32;
        let ratio = c.compress_ratio;
        let n_top = c.idx_top_k / ratio;

        let qf = self.mm(&a.q_gate, x); // T × 8192
        tr.put_l("Qcur_full", il, &qf);
        let kf = self.mm(&a.k, x); // T × 512
        let vf = self.mm(&a.v, x); // T × 512
        tr.put_l("Kcur", il, &kf);
        tr.put_l("Vcur", il, &vf);
        let qn = vecf(w, &a.q_norm);
        let kn = vecf(w, &a.k_norm);
        let mut q = vec![0f32; t_n * nh * hd];
        let mut gate = vec![0f32; t_n * nh * hd];
        let mut k = vec![0f32; t_n * nkv * hd];
        for t in 0..t_n {
            for h in 0..nh {
                let src = &qf[t * 2 * nh * hd + 2 * h * hd..];
                q[(t * nh + h) * hd..(t * nh + h + 1) * hd].copy_from_slice(&rms_norm(
                    &src[..hd],
                    Some(&qn),
                    eps,
                ));
                gate[(t * nh + h) * hd..(t * nh + h + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
            }
            for j in 0..nkv {
                let o = (t * nkv + j) * hd;
                k[o..o + hd].copy_from_slice(&rms_norm(&kf[o..o + hd], Some(&kn), eps));
            }
        }
        tr.put_l("Qcur_normed", il, &q);
        tr.put_l("Kcur_normed", il, &k);
        for t in 0..t_n {
            let rc = mrope_cache(pos[pos0 + t], c.rope_dims, base);
            for h in 0..nh {
                rope_apply(&mut q[(t * nh + h) * hd..(t * nh + h + 1) * hd], &rc);
            }
            for j in 0..nkv {
                rope_apply(&mut k[(t * nkv + j) * hd..(t * nkv + j + 1) * hd], &rc);
            }
        }
        tr.put_l("Qcur", il, &q);
        tr.put_l("Kcur", il, &k);
        tr.put_l("Vcur", il, &vf);
        let (mut kc, mut vc) = (k.clone(), vf.clone());
        self.kv_round(&mut kc);
        self.kv_round(&mut vc);
        cache.k.extend_from_slice(&kc);
        cache.v.extend_from_slice(&vc);

        // indexer keys: raw keys cached, complete blocks pooled (f16 in every quantised K/V format)
        let mut kraw = self.mm(&a.idx_k, x); // T × 128
        tr.put_l("indexer_k_raw", il, &kraw);
        self.kv_round_idx(&mut kraw);
        cache.idx_raw.extend_from_slice(&kraw);
        let ikn = vecf(w, &a.idx_k_norm);
        let n_tok = pos0 + t_n;
        let mut new_pooled = Vec::new();
        for b in cache.idx_pooled.len() / ihd..n_tok / ratio {
            let mut m = vec![0f32; ihd];
            for r in 0..ratio {
                let row = &cache.idx_raw[(b * ratio + r) * ihd..(b * ratio + r + 1) * ihd];
                for i in 0..ihd {
                    m[i] += row[i];
                }
            }
            m.iter_mut().for_each(|v| *v /= ratio as f32);
            let mut p = rms_norm(&m, Some(&ikn), eps);
            // roped at the block's first member
            rope_apply(&mut p, &mrope_cache(pos[b * ratio], c.rope_dims, base));
            new_pooled.extend_from_slice(&p);
            self.kv_round_idx(&mut p);
            cache.idx_pooled.extend_from_slice(&p);
        }
        tr.put_l("indexer_pool_k_new", il, &new_pooled);

        let iqf = self.mm(&a.idx_q, x); // T × 512
        let iqn = vecf(w, &a.idx_q_norm);
        let mut iq = vec![0f32; t_n * ih * ihd];
        for t in 0..t_n {
            let rc = mrope_cache(pos[pos0 + t], c.rope_dims, base);
            for hh in 0..ih {
                let o = (t * ih + hh) * ihd;
                let mut v = rms_norm(&iqf[o..o + ihd], Some(&iqn), eps);
                rope_apply(&mut v, &rc);
                iq[o..o + ihd].copy_from_slice(&v);
            }
        }
        tr.put_l("indexer_q", il, &iq);

        // per query token: block scores, selection, attention over the selected cells
        let iscale = 1.0 / (ihd as f32).sqrt();
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let n_rep = nh / nkv;
        let nv_of = |t: usize| (pos0 + t + 1) / ratio;
        let scores: Vec<Vec<f32>> = (0..t_n)
            .into_par_iter()
            .map(|t| {
                (0..nv_of(t))
                    .map(|b| {
                        let pb = &cache.idx_pooled[b * ihd..(b + 1) * ihd];
                        let mut s = 0f32;
                        for hh in 0..ih {
                            let qv = &iq[(t * ih + hh) * ihd..(t * ih + hh + 1) * ihd];
                            s += ops::dot(qv, pb).max(0.0);
                        }
                        s * iscale
                    })
                    .collect()
            })
            .collect();
        // the model's rule: the n_top best blocks of each query (all of them while there are no more)
        let exact: Vec<Vec<u32>> = scores.par_iter().map(|s| top_blocks(s, n_top)).collect();
        let shared = tr.sel.map(|sh| share(sh, pos0, &scores, &exact, n_top));
        let want_p = tr.on && shared.is_none() && !tr.sel_stats.is_empty();
        let sel = shared.as_ref().unwrap_or(&exact);
        let per_tok: Vec<(Vec<f32>, Vec<f32>)> = (0..t_n)
            .into_par_iter()
            .map(|t| {
                let r = pos0 + t;
                let nv = nv_of(t);
                let mut cells: Vec<usize> = sel[t]
                    .iter()
                    .flat_map(|&b| b as usize * ratio..(b as usize + 1) * ratio)
                    .collect();
                cells.extend(nv * ratio..=r); // tail: the incomplete block of the token
                let mut o = vec![0f32; nh * hd];
                // mean over the heads of the attention weight of every cell (selection statistics)
                let mut pbar = vec![0f32; if want_p { cells.len() } else { 0 }];
                for h in 0..nh {
                    let j = h / n_rep;
                    let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    let s: Vec<f32> = cells
                        .iter()
                        .map(|&cc| {
                            ops::dot(qh, &cache.k[(cc * nkv + j) * hd..(cc * nkv + j + 1) * hd])
                                * kq_scale
                        })
                        .collect();
                    let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let e: Vec<f64> = s.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    let oh = &mut o[h * hd..(h + 1) * hd];
                    let mut acc = vec![0f64; hd];
                    for (&cc, &p) in cells.iter().zip(&e) {
                        let vr = &cache.v[(cc * nkv + j) * hd..(cc * nkv + j + 1) * hd];
                        for i in 0..hd {
                            acc[i] += p * vr[i] as f64;
                        }
                    }
                    for i in 0..hd {
                        oh[i] = (acc[i] / sum) as f32;
                    }
                    for (pb, &p) in pbar.iter_mut().zip(&e) {
                        *pb += (p / sum / nh as f64) as f32;
                    }
                }
                (o, pbar)
            })
            .collect();
        if want_p {
            for &sh in &tr.sel_stats.clone() {
                let alt = share(sh, pos0, &scores, &exact, n_top);
                let mut stat = Vec::new();
                for t in (0..t_n).filter(|&t| nv_of(t) > n_top) {
                    let (mut missing, mut mass) = (0usize, 0f32);
                    for (i, b) in exact[t].iter().enumerate() {
                        if alt[t].binary_search(b).is_err() {
                            missing += 1;
                            mass += per_tok[t].1[i * ratio..(i + 1) * ratio].iter().sum::<f32>();
                        }
                    }
                    let extra = alt[t].len() - (n_top - missing);
                    stat.extend([missing as f32, extra as f32, mass]);
                }
                tr.put_l(&format!("sel_stat_{}", sh.name()), il, &stat);
            }
        }
        let mut o = Vec::with_capacity(t_n * nh * hd);
        let mut all_scores = Vec::new();
        let mut all_chosen = Vec::new();
        for (t, (ot, _)) in per_tok.into_iter().enumerate() {
            if tr.on {
                all_scores.extend_from_slice(&scores[t]);
                if nv_of(t) > n_top {
                    all_chosen.extend(exact[t].iter().map(|&b| b as f32));
                }
            }
            o.extend(ot);
        }
        tr.put_l("indexer_score_ours", il, &all_scores);
        // sorted ids of the n_top picked blocks, for every token that has more than n_top visible blocks
        tr.put_l("indexer_topk_ours", il, &all_chosen);
        tr.put_l("attn_pregate", il, &o);
        let gs: Vec<f32> = gate.iter().map(|&v| sigmoid(v)).collect();
        tr.put_l("gate_sigmoid", il, &gs);
        for (ov, g) in o.iter_mut().zip(&gs) {
            *ov *= g;
        }
        tr.put_l("attn_gated", il, &o);
        let out = self.mm(&a.out, &o);
        tr.put_l("attn_output", il, &out);
        out
    }
}

/// Ascending ids of the `n_top` best-scored blocks (ties: the lower id), or of all blocks while there
/// are no more than that.
fn top_blocks(scores: &[f32], n_top: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
    if idx.len() > n_top {
        idx.select_nth_unstable_by(n_top - 1, |&x, &y| {
            scores[y as usize]
                .total_cmp(&scores[x as usize])
                .then(x.cmp(&y))
        });
        idx.truncate(n_top);
        idx.sort_unstable();
    }
    idx
}

/// TODO F20: one selection per round of `sh.round` consecutive positions (rounds by absolute position)
/// instead of one per query. Every query keeps the causal mask: of the round's blocks it reads those
/// complete at its own position, so the earlier queries of a round can end up with fewer than `n_top`.
fn share(
    sh: SelShare,
    pos0: usize,
    scores: &[Vec<f32>],
    exact: &[Vec<u32>],
    n_top: usize,
) -> Vec<Vec<u32>> {
    let t_n = scores.len();
    let mut out = Vec::with_capacity(t_n);
    let mut t0 = 0;
    while t0 < t_n {
        let t1 = t_n.min(((pos0 + t0) / sh.round + 1) * sh.round - pos0);
        let set: Vec<u32> = match sh.mode {
            SelMode::Last => exact[t1 - 1].clone(),
            SelMode::Union => {
                let mut s: Vec<u32> = exact[t0..t1].iter().flatten().copied().collect();
                s.sort_unstable();
                s.dedup();
                s
            }
            SelMode::Sum => {
                let mut acc = vec![0f32; scores[t1 - 1].len()];
                for s in &scores[t0..t1] {
                    for (a, v) in acc.iter_mut().zip(s) {
                        *a += v;
                    }
                }
                top_blocks(&acc, n_top)
            }
        };
        for s in &scores[t0..t1] {
            let nv = s.len() as u32;
            out.push(set.iter().copied().filter(|&b| b < nv).collect());
        }
        t0 = t1;
    }
    out
}
