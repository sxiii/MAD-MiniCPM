use super::*;

const B: u64 = Config::PARK_BUDGET;

#[test]
fn long_main_survives_four_short_branches() {
    // At each switch park the departing live sequence. The fourth child
    // displaces the first child, and returning to main needs no further eviction.
    let mut shelf = Vec::new();
    for used in 1..=4 {
        for i in victims(&shelf, 3, B, 1 << 30, None, false, false)
            .unwrap()
            .into_iter()
            .rev()
        {
            shelf.remove(i);
        }
        shelf.push(Entry {
            tokens: if used == 1 { 60000 } else { 3000 },
            ..e(1, used, false)
        });
    }
    assert_eq!(shelf.iter().map(|e| e.used).collect::<Vec<_>>(), [1, 3, 4]);
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(1), false, false),
        Some(vec![])
    );
    assert!(retention(60000, 1, 100) < retention(3000, 100, 100));
}

#[test]
fn custom_limits() {
    let shelf = [e(1, 1, false), e(1, 2, false), e(1, 3, false)];
    assert_eq!(
        victims(&shelf, 3, 8 << 30, 3 << 30, Some(2), true, false),
        Some(vec![0])
    );
    assert_eq!(
        victims(&shelf, 3, 2 << 30, 2 << 30, None, false, false),
        Some(vec![0, 1, 2])
    );
    assert_eq!(victims(&shelf, 0, B, 1, None, false, false), None);
}

fn e(gib: u64, used: u64, handed: bool) -> Entry {
    Entry {
        bytes: gib << 30,
        tokens: 1000,
        used,
        handed,
    }
}

#[test]
fn room() {
    let shelf = [e(1, 1, false), e(1, 2, false), e(1, 3, false)];
    // full shelf: the least recently used goes
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, None, false, false),
        Some(vec![0])
    );
    // the sequence that comes back whole leaves the shelf: nothing has to go for the count
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(1), false, false),
        Some(vec![])
    );
    // it stays (only a prefix is copied back): another one goes, never the kept one
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(1), true, false),
        Some(vec![1])
    );
    assert_eq!(
        victims(&shelf, 3, B, 1 << 30, Some(3), true, false),
        Some(vec![0])
    );
    // the byte budget (4 GiB): two go for 3 GiB, the kept one is not among them
    assert_eq!(
        victims(&shelf, 3, B, 3 << 30, Some(2), true, false),
        Some(vec![0, 2])
    );
    // no room beside the kept one: nothing goes
    assert_eq!(victims(&shelf, 3, B, 4 << 30, Some(2), true, false), None);
    assert_eq!(
        victims(&shelf[..1], 1, B, 1 << 30, Some(1), true, false),
        None
    );
    assert_eq!(
        victims(&shelf[..1], 1, B, 1 << 30, Some(1), false, false),
        Some(vec![])
    );
    // TODO MA5: the kept one leaves, so the new one has the whole budget — two of 2.2 GiB swap
    let big = [e(3, 1, false)];
    assert_eq!(
        victims(&big, 3, B, 3 << 30, Some(1), false, false),
        Some(vec![])
    );
    assert_eq!(victims(&big, 3, B, 3 << 30, Some(1), true, false), None);
    // ... and a third one beside them goes only when the two that stay do not fit
    let two = [e(1, 1, false), e(3, 2, false)];
    assert_eq!(
        victims(&two, 3, B, 3 << 30, Some(2), false, false),
        Some(vec![])
    );
    assert_eq!(
        victims(&two, 3, B, 4 << 30, Some(2), false, false),
        Some(vec![0])
    );
    // handed over: an older handed-over sequence goes whatever the count ...
    let shelf = [e(0, 1, true), e(1, 2, false)];
    assert_eq!(
        victims(&shelf, 3, B, 1 << 20, None, false, true),
        Some(vec![0])
    );
    // ... unless it is the one that comes back (it gives its blocks) — and two cannot stay
    assert_eq!(
        victims(&shelf, 3, B, 1 << 20, Some(1), false, true),
        Some(vec![])
    );
    assert_eq!(victims(&shelf, 3, B, 1 << 20, Some(1), true, true), None);
    // a copied live sequence beside a handed-over one that stays
    assert_eq!(
        victims(&shelf, 3, B, 1 << 20, Some(1), true, false),
        Some(vec![])
    );
}

fn candidate(used: u64) -> Candidate {
    Candidate::new(60, used, false, vec![1, 2, 4, 8, 9], &[1, 8])
}

#[test]
fn thin_just_enough_after_mandatory_evictions() {
    let shelf = [candidate(3), candidate(1), candidate(2)];
    let live = candidate(4);
    // Capacity already forces index 1 out. One more byte means just one slot on index 2.
    let p = plan(&shelf, &live, 3, 179, None, false, 10).unwrap();
    assert_eq!(p.gone, [1]);
    assert_eq!(p.thin, [(2, vec![2])]);
    let p = plan(&shelf, &live, 3, 180, None, false, 10).unwrap();
    assert_eq!(p.gone, [1]);
    assert!(p.thin.is_empty());
    let p = plan(&shelf, &live, 4, 160, None, false, 10).unwrap();
    assert!(p.gone.is_empty());
    assert_eq!(p.thin.len(), 4);
    for (_, drops) in p.thin {
        assert_eq!(drops, [2, 4]);
    }
}

#[test]
fn protect_the_returning_conversation() {
    let shelf = [candidate(1)];
    let live = candidate(2);
    assert!(plan(&shelf, &live, 2, 99, Some(1), true, 10).is_none());
    assert!(plan(&shelf, &live, 2, 39, None, false, 10).is_none());
    for (stays, budget) in [(true, 100), (false, 40)] {
        let p = plan(&shelf, &live, 2, budget, Some(1), stays, 10).unwrap();
        assert!(p.gone.is_empty());
        assert_eq!(p.thin, [(1, vec![2, 4])]);
    }
}
