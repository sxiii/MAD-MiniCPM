use super::*;

#[test]
fn mt19937_matches_the_standard() {
    // C++11 [rand.predef]: the 10000th output of a default-constructed mt19937 (seed 5489) is 4123659995.
    let mut m = Mt19937::new(5489);
    let mut v = 0;
    for _ in 0..10_000 {
        v = m.next_u32();
    }
    assert_eq!(v, 4_123_659_995);
}

#[test]
#[allow(clippy::excessive_precision)] // the literals are printf("%.17g") output of the C++ program
fn uniform_matches_libstdcxx() {
    // g++ 16.2 / libstdc++: std::mt19937 r(s); std::uniform_real_distribution<double> d(0.0f, 1.0f); d(r) × 3
    let want: [[f64; 3]; 3] = [
        [0.99718480823026556, 0.93255736136816547, 0.128124447772306],
        [
            0.18508208157401412,
            0.93154086359448873,
            0.94773061097358879,
        ],
        [
            0.070724880451056613,
            0.83994904246836621,
            0.12132857932963054,
        ],
    ];
    for (s, w) in want.iter().enumerate() {
        let mut m = Mt19937::new(s as u32 + 1);
        for &v in w {
            assert_eq!(m.uniform(), v);
        }
    }
}

#[test]
fn params_layout() {
    assert_eq!(std::mem::size_of::<SampleParams>(), 296);
    assert_eq!(std::mem::offset_of!(SampleParams, rnd), 32);
    assert_eq!(SampleOut::BYTES, 528);
}

/// TODO B10: the head read from memory equals the whole struct's head.
#[test]
fn pick_is_the_head() {
    assert_eq!(std::mem::offset_of!(SampleOut, pad) as u64 + 4, Pick::BYTES);
    let mut o = SampleOut {
        token: 151_645,
        n: 17,
        margin: -2.75,
        pad: 0xdead,
        ids: [7; KEEP as usize],
        probs: [0.5; KEEP as usize],
    };
    o.ids[0] = 151_645;
    // SAFETY: repr(C) plain old data
    let b = unsafe {
        std::slice::from_raw_parts(
            &o as *const SampleOut as *const u8,
            SampleOut::BYTES as usize,
        )
    };
    assert_eq!(Pick::from_bytes(b), o.pick());
    assert_eq!(
        Pick::from_bytes(&b[..16]),
        Pick {
            token: 151_645,
            n: 17,
            margin: -2.75,
            alt: 0xdead,
        }
    );
}

#[test]
fn reference_chain() {
    let l = [1.0f32, 3.0, 3.0, 2.0, f32::NAN, -1.0];
    // greedy: highest logit, lower id on ties
    assert_eq!(reference(&l, &SampleParams::greedy()).token, 1);
    // top_k 3 keeps ids 1, 2, 3 in that order; rnd near 1 picks the last
    let mut p = SampleParams {
        top_k: 3,
        top_p: 1.0,
        rnd: 0.999,
        ..SampleParams::bench()
    };
    let r = reference(&l, &p);
    assert_eq!(r.ids, vec![1, 2, 3]);
    assert_eq!(r.token, 3);
    // presence penalty on token 1 moves token 2 to the front
    p.present = 0.5;
    p.n_hist = 2;
    p.hist[..2].copy_from_slice(&[1, 1]);
    p.rnd = 0.0;
    assert_eq!(reference(&l, &p).ids, vec![2, 1, 3]);
}
