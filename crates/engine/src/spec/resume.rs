//! Where a request starts: the state the decoder holds, a checkpoint of it, or a parked sequence.

use super::*;

/// Without conversation IDs only infer a rewrite when recent history survives
/// beyond the first edit. Skip generic final template tokens. A shared system
/// header alone, or a wholly replaced history, cannot distinguish two branches.
fn rewritten(old: &[u32], prompt: &[u32], same: usize) -> bool {
    const SPAN: usize = 128;
    let Some(end) = old.len().checked_sub(32) else {
        return false;
    };
    if end < same + SPAN {
        return false;
    }
    let anchor = &old[end - SPAN..end];
    if anchor.iter().all(|&t| t == anchor[0]) {
        return false;
    }
    prompt[same..].windows(SPAN).any(|w| w == anchor)
}

/// Brings the decoder to the longest prefix of `prompt` whose state is still at hand — the live
/// sequence, one of its checkpoints, or a parked sequence (which is brought back, or whose prefix
/// is copied back when the request branches off it early) — and parks the live
/// sequence first when this request leaves it early and `park` > 0. Returns the number of prompt
/// tokens whose state is kept (0 = the decoder was reset). The caller then installs the new marks.
pub(super) fn resume(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    spec: bool,
    park: usize,
) -> Result<usize> {
    let np = prompt.len();
    // Positions whose state can be kept: the common prefix with what the decoder holds, and never the
    // last prompt token (its step produces the first prediction). `r_live` = where the live sequence
    // can be resumed inside it.
    let same = common(prompt, &sess.seq[..sess.fed]).min(np - 1);
    let r_live = if sess.spec != spec {
        0
    } else if sess.fed > 0 && sess.fed <= same {
        sess.fed
    } else {
        dec.checkpoint_at(same as u32).map_or(0, |c| c as usize)
    };
    // The same for the parked sequences: is one of them the better start?
    let mut shared = if sess.spec == spec { same } else { 0 };
    let best = sess
        .shelf
        .iter()
        .filter(|s| s.spec == spec)
        .filter_map(|s| {
            let c = common(prompt, &s.seq).min(np - 1);
            shared = shared.max(c);
            s.p.checkpoint_at(c as u32).map(|r| (r as usize, s.used))
        })
        .max()
        .filter(|&(r, _)| r >= r_live + SWAP_MIN);
    // ... or another resident sequence (TODO MA2): its prefix is copied on the card and it stays
    // as it is. A parked sequence that reaches as far comes first: it leaves the shelf for it.
    let fork = (sess.fork_source(dec, prompt, spec, &mut shared))
        .filter(|&(r, _)| r >= r_live + SWAP_MIN && best.is_none_or(|(b, _)| r > b));
    let best = best.filter(|_| fork.is_none());
    st.prefix = shared;
    // A request that leaves the parked sequence before the end of that sequence's own prompt is
    // another branch of it (a sub-agent on the shared system prompt, an edited history): the
    // prefix is copied back and the sequence stays parked, so its own continuation still finds
    // all of it. A request that reaches the end of its prompt continues it: it comes back whole.
    // Two handed-over sequences cannot both stay (the shelf holds one set of host blocks): the
    // parked one then comes back whole as before.
    let stays = best.is_some_and(|(r, used)| {
        let s = sess.shelf.iter().find(|s| s.used == used).unwrap();
        common(prompt, &s.seq) + 1 < s.np
            && s.seq.len() >= r + SWAP_MIN
            && !(s.p.handed() && sess.fed > 0 && dec.parks_handed(sess.fed as u32))
    });
    // The live sequence goes to host memory when this request leaves it before the end of its own
    // prompt (not the usual case of a re-rendered answer) and that costs at least SWAP_MIN tokens of
    // state. Its end gets a checkpoint first: a parked sequence resumes at checkpoints only.
    let t_swap = Instant::now();
    let leaves = sess.fed > 0 && same + 1 < sess.np && sess.fed >= r_live + SWAP_MIN;
    let other = best.is_some() || fork.is_some();
    let rewrite = leaves
        && !other
        && park > 0
        && sess.shelf.len() >= park
        && sess.spec == spec
        && rewritten(&sess.seq[..sess.np.min(sess.fed)], prompt, same);
    if other || (leaves && !rewrite) {
        let keep = best.map(|(_, used)| used);
        sess.park_current(dec, st, park, keep, stays, Some(r_live))?;
    }
    // a parked sequence that comes back at its end goes on as if it had never left
    let mut back = None;
    let (same, r_live) = match best {
        Some((resume, used)) => {
            let i = sess.shelf.iter().position(|s| s.used == used).unwrap();
            let s = &sess.shelf[i];
            st.cache_events.push(CacheEvent::Restore {
                tokens: s.seq.len(),
                handed: s.p.handed(),
                reused: resume,
                retained: stays,
                branch: common(prompt, &s.seq) + 1 < s.np,
            });
            if stays {
                // used just now: the last to go when room is needed
                sess.clock += 1;
                sess.shelf[i].used = sess.clock;
                dec.unpark_copy(&sess.shelf[i].p, resume as u32)?;
                sess.marks = sess.shelf[i].marks.clone();
            } else {
                let s = sess.shelf.remove(i);
                back = (resume == s.seq.len()).then_some((resume as u32, s.end_win, s.end_new));
                dec.unpark_prefix(s.p, resume as u32)?;
                sess.marks = s.marks;
            }
            st.unparked = true;
            (resume, resume)
        }
        None => match fork {
            Some((r, from)) => {
                dec.seq_fork(from, r as u32)?;
                sess.marks = sess.away[from].as_ref().unwrap().marks.clone();
                st.forked = true;
                // its own checkpoint there: a later cut back must not depend on the other sequence
                checkpoint(dec, st, r, None, &[r])?;
                (r, r)
            }
            None => (same, r_live),
        },
    };
    if st.parked || st.park_refused || st.unparked || st.forked {
        st.swap_s = t_swap.elapsed().as_secs_f64();
    }
    let at_end = !st.unparked && !st.forked && sess.fed > 0 && sess.fed == r_live;
    let start = if r_live == 0 {
        dec.reset()?;
        0
    } else {
        // later checkpoints are no prefixes of this prompt (none exist when resuming at the end)
        dec.checkpoint_trim(same as u32, false);
        if (st.unparked && stays) || st.forked {
            // the copy left the decoder at the checkpoint
        } else if st.parked && !st.unparked {
            // the live sequence was parked just now: the decoder still holds its cells, the
            // checkpoints went along with it
            dec.restore_from(&sess.shelf.last().unwrap().p, r_live as u32)?;
        } else if !at_end {
            dec.restore(r_live as u32)?;
        }
        if let Some((len, win, new)) = back {
            if win {
                dec.step_first(len);
            }
            if new {
                dec.checkpoint_drop(len);
            }
        }
        r_live
    };
    // one sequence too many: use the same policy (after the restore above, which may read it)
    while sess.shelf.len() > park {
        let i = (0..sess.shelf.len())
            .min_by_key(|&i| {
                let s = &sess.shelf[i];
                shelf::retention(s.seq.len() as u32, s.used, sess.clock)
            })
            .unwrap();
        sess.evict(dec, st, i, "shelf_count");
    }
    st.reused = start;
    st.resume = match () {
        _ if start == 0 => Resume::Reset,
        _ if st.unparked => Resume::Parked,
        _ if st.forked => Resume::Fork,
        _ if at_end => Resume::Live,
        _ => Resume::Checkpoint,
    };
    Ok(start)
}

/// The start of [`generate_in`]: [`resume`], a reset when an image cell lies where no chunk
/// reaches from that start, the image cells placed, and the prompt added to the draft shortlist,
/// each timed into `st` (TODO DC2). Returns the first position to decode.
#[allow(clippy::too_many_arguments)]
pub(super) fn begin(
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    plan: &images::Plan<'_>,
    spec: bool,
    park: usize,
    prefill: bool,
) -> Result<usize> {
    let (np, t) = (prompt.len(), Instant::now());
    let mut start = resume(dec, sess, st, plan.ident(prompt), spec, park)?;
    let ch = Chunks::new(np, dec.ctx as usize);
    // image cells that no chunk reaches from this start: the prompt is decoded from its beginning
    if start > 0 && prefill && (ch.end(start)..np - 1).any(|c| plan.is_image(c)) {
        dec.reset()?;
        (start, st.reused, st.resume) = (0, 0, Resume::Reset);
    }
    st.pre_resume_s = t.elapsed().as_secs_f64();
    plan.place(dec, start, np, prefill);
    let t = Instant::now();
    // whatever is in the context is likely to be produced again: make it draftable
    for &tok in prompt {
        dec.shortlist_add(tok);
    }
    st.pre_short_s = t.elapsed().as_secs_f64();
    Ok(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_shelf_preserves_other_conversations_on_history_rewrite() {
        let live: Vec<_> = (0..8000).collect();
        let mut next = live.clone();
        next.drain(1200..3200);
        next.extend(9000..9100);
        assert!(rewritten(&live, &next, common(&live, &next)));
        next[1200..].fill(42);
        assert!(!rewritten(&live, &next, common(&live, &next)));
        assert!(!rewritten(&live, &live[..5000], 5000));
    }
}
