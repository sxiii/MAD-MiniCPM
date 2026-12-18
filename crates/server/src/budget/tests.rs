use super::*;

const END: u32 = 9;

fn budget(n: usize) -> Budget {
    Budget {
        n,
        end_id: END,
        tool_id: None,
        forced: vec![1, END, 2],
    }
}

#[test]
fn tool_call_takes_over_before_the_budget_expires() {
    let mut t = Track::new(Budget {
        tool_id: Some(10),
        ..budget(2)
    });
    assert_eq!(t.step(&[6, 10, 7]), (3, false));
    assert_eq!(t.step(&[7, 8]), (2, false));
    assert!(!t.spent);
}

#[test]
fn zero_cuts_before_the_first_token() {
    let mut t = Track::new(budget(0));
    assert_eq!(t.push(&[5, 6]), Step::Spent { keep: 0 });
    assert_eq!(t.n, 0);
    // done: a later slice is not counted again
    assert_eq!(t.push(&[7]), Step::Think { keep: 1 });
    assert_eq!(t.n, 0);
}

#[test]
fn zero_with_end_first() {
    let mut t = Track::new(budget(0));
    assert_eq!(t.push(&[END, 5]), Step::Spent { keep: 0 });
    assert!(t.done);
}

#[test]
fn reached_mid_round() {
    // budget 5, slices of 4: the second one goes past it
    let mut t = Track::new(budget(5));
    assert_eq!(t.push(&[1, 2, 3, 4]), Step::Think { keep: 4 });
    assert_eq!(t.push(&[5, 6, 7, 8]), Step::Spent { keep: 1 });
    assert_eq!(t.n, 5);
    assert!(t.done);
}

#[test]
fn end_inside_the_budget() {
    // budget 5, the slice holds `</think>` at 3: the model closed it inside the budget
    let mut t = Track::new(budget(5));
    assert_eq!(t.push(&[1, 2, 3, END, 4]), Step::Closed { at: 3 });
    assert_eq!(t.n, 4);
}

#[test]
fn reached_exactly() {
    let mut t = Track::new(budget(4));
    assert_eq!(t.push(&[1, 2, 3, 4]), Step::Spent { keep: 4 });
    assert_eq!(t.n, 4);
}

#[test]
fn closed_before_the_budget() {
    let mut t = Track::new(budget(10));
    assert_eq!(t.push(&[1, 2]), Step::Think { keep: 2 });
    assert_eq!(t.push(&[3, END]), Step::Closed { at: 1 });
    assert_eq!(t.n, 4);
    assert!(t.done);
}

#[test]
fn end_after_the_budget_position() {
    let mut t = Track::new(budget(3));
    assert_eq!(t.push(&[1, 2, 3, END]), Step::Spent { keep: 3 });
    assert_eq!(t.n, 3);
    // the forced tokens end the block; nothing more is counted
    assert_eq!(t.push(&[4, 5]), Step::Think { keep: 2 });
    assert_eq!(t.n, 3);
}

#[test]
fn end_after_the_budget_in_a_later_slice() {
    let mut t = Track::new(budget(3));
    assert_eq!(t.push(&[1, 2]), Step::Think { keep: 2 });
    assert_eq!(t.push(&[3, 4, END]), Step::Spent { keep: 1 });
    assert_eq!(t.n, 3);
}

#[test]
fn tokens_after_the_end_in_the_same_slice_are_kept() {
    let b = budget(100);
    let end = b.end_id;
    let mut t = Track::new(b);
    assert_eq!(t.step(&[end + 1, end, end + 2, end + 3]), (4, false));
    assert_eq!(t.step(&[end + 4]), (1, false));
}

#[test]
fn usage_matches_the_output_across_a_forced_close() {
    #[derive(Default)]
    struct Capture(Vec<u32>);
    impl Sink for Capture {
        fn tokens(&mut self, toks: &[u32]) -> bool {
            self.0.extend(toks);
            true
        }
        fn finish(
            self: Box<Self>,
            _: std::result::Result<crate::worker::GenStats, crate::worker::Failure>,
        ) {
        }
    }
    let mut sink = Capture::default();
    let g = run(
        &[8],
        &budget(1),
        6,
        &AtomicBool::new(false),
        &mut sink,
        |prompt, n, emit| {
            let tokens = if prompt.len() == 1 {
                vec![3, 4, 5]
            } else {
                assert_eq!(prompt, [8, 3, 1, END, 2]);
                assert_eq!(n, 2);
                vec![6, 7]
            };
            let cancelled = !emit(&tokens);
            Ok(spec::Generated {
                tokens,
                cancelled,
                stats: Default::default(),
                drafts: vec![],
                eog: false,
                first_logits: None,
            })
        },
    )
    .unwrap();
    assert_eq!(sink.0, [3, 1, END, 2, 6, 7]);
    assert_eq!(g.tokens, sink.0);
}

#[test]
fn second_stage_preserves_the_original_resume_and_all_parking_events() {
    let run = |first| spec::Generated {
        tokens: Vec::new(),
        eog: false,
        drafts: Vec::new(),
        first_logits: None,
        cancelled: false,
        stats: spec::Stats {
            reused: if first { 45 } else { 51 },
            prefix: if first { 49 } else { 53 },
            resume: if first {
                spec::Resume::Live
            } else {
                spec::Resume::Parked
            },
            parked: first,
            unparked: !first,
            park_refused: !first,
            switched: !first,
            forked: !first,
            switch_s: 0.25,
            swap_s: 0.5,
            thinned: 2,
            evicted: 1,
            ckpts: 3,
            ckpt_s: 0.125,
            cache_events: vec![spec::CacheEvent::Evict {
                tokens: if first { 123 } else { 456 },
                handed: first,
                reason: "shelf_count",
            }],
            ..Default::default()
        },
    };
    let s = merge(run(true), run(false)).stats;
    assert_eq!((s.reused, s.prefix, s.resume), (45, 49, spec::Resume::Live));
    assert!(s.parked && s.unparked && s.park_refused && s.switched && s.forked);
    assert_eq!((s.thinned, s.evicted, s.ckpts), (4, 2, 6));
    assert_eq!((s.switch_s, s.swap_s, s.ckpt_s), (0.5, 1.0, 0.25));
    assert!(matches!(
        s.cache_events.as_slice(),
        [
            spec::CacheEvent::Evict { tokens: 123, .. },
            spec::CacheEvent::Evict { tokens: 456, .. }
        ]
    ));
}
