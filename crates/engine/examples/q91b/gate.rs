//! Release rule agreed in TODO-history 9.1b. Compare the same, complete sets at
//! full precision. Never base a verdict on rounded percentages or partial dumps.
use super::Agg;

pub(super) const SETS: [&str; 7] = [
    "text-short text 64 512 steps",
    "text-deep text 2560 512 prefill",
    "code-steps code 64 1984 steps",
    "code-deep code 2048 2048 prefill",
    "agent-steps agent 64 1600 steps",
    "agent-deep agent 1664 1664 prefill",
    "long-20k long 18432 1024 prefill",
];

impl Agg {
    fn kl_sum(&self) -> f64 {
        self.rows.iter().map(|(_, r)| r.kl).sum()
    }
    fn matches(&self) -> usize {
        self.rows.iter().filter(|(_, r)| r.same).count()
    }
    pub(super) fn nll_shift(&self) -> (f64, f64) {
        let n = self.rows.len() as f64;
        let delta = || self.rows.iter().map(|(_, r)| r.nll_b - r.nll_a);
        let mean = delta().sum::<f64>() / n;
        let var = delta().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, (var / n).sqrt())
    }

    fn within_spread(&self, control: &Self) -> bool {
        !self.rows.is_empty()
            && self
                .rows
                .iter()
                .map(|r| r.0)
                .eq(control.rows.iter().map(|r| r.0))
            && self.kl_sum() <= control.kl_sum()
            && self.matches() >= control.matches()
    }

    fn within_two_se(&self) -> bool {
        let (mean, se) = self.nll_shift();
        mean.is_finite() && se.is_finite() && mean.abs() <= 2.0 * se
    }
}

pub(super) fn check(label: &str, per_set: &[(String, String, Agg)], pooled: &Agg) {
    let candidate = format!("lvk vs {label}");
    let cpu_pair = format!("lcpu vs {label}");
    let mut passed = 0;
    for (spec, n) in SETS.iter().zip([512, 512, 1984, 2048, 475, 416, 1024]) {
        let set = spec.split_whitespace().next().unwrap();
        let find = |pair: &str| {
            let (_, _, a) = per_set
                .iter()
                .find(|(k, s, _)| k == pair && s.split_whitespace().next() == Some(set))
                .unwrap_or_else(|| panic!("missing {pair} for {set}"));
            assert_eq!(a.rows.len(), n, "{set} {pair} scored positions");
            a
        };
        if set.starts_with("text-") {
            let cpu = find(&cpu_pair);
            let within = cpu.kl_sum() / n as f64 <= 0.02
                && cpu.matches() * 100 >= n * 95
                && cpu.rows.iter().all(|(_, r)| r.same || r.margin < 0.5)
                && cpu.nll_shift().0.abs() <= 0.02;
            let status = if within { "PASS" } else { "FAIL" };
            println!("9.1 CPU {set} {status} (diagnostic only)");
        }
        let control = find("lcpu vs lvk");
        let engine = find(&candidate);
        if engine.within_spread(control) {
            passed += 1;
        } else {
            eprintln!(
                "{set} outside reference spread, mean KL {:.7} vs {:.7}, top-1 {}/{} vs {}/{}",
                engine.kl_sum() / n as f64,
                control.kl_sum() / n as f64,
                engine.matches(),
                n,
                control.matches(),
                n
            );
        }
    }
    assert_eq!(pooled.rows.len(), 6971, "pooled scored positions");
    let (d, se) = pooled.nll_shift();
    println!(
        "9.1b {label} {passed}/7 sets within reference spread, pooled Δ NLL {d:+.7} ± {se:.7} (SE)"
    );
    assert!(
        passed == SETS.len() && pooled.within_two_se(),
        "outside 9.1b quality limits"
    );
}

#[cfg(test)]
mod tests {
    use super::super::Row;
    use super::*;

    fn rows(kl: f64, same: bool, dn: f64) -> Agg {
        let r = Row {
            kl,
            same,
            margin: 0.,
            nll_a: 1.,
            nll_b: 1. + dn,
        };
        Agg {
            rows: vec![(3, r), (4, r)],
        }
    }

    #[test]
    fn spread_requires_both_metrics_and_identical_positions() {
        let control = rows(0.01, true, 0.);
        assert!(control.within_spread(&control));
        assert!(!rows(0.0100001, true, 0.).within_spread(&control));
        assert!(!rows(0.001, false, 0.).within_spread(&control));
        let mut shifted = control.clone();
        shifted.rows[1].0 += 1;
        assert!(!shifted.within_spread(&control));
        assert!(!Agg::default().within_spread(&Agg::default()));
    }

    #[test]
    #[should_panic(expected = "missing lcpu vs echeck for text-short")]
    fn incomplete_comparison_cannot_pass() {
        check("echeck", &[], &Agg::default());
    }

    #[test]
    fn nll_uses_paired_differences_in_both_directions() {
        assert!(rows(0., true, 0.).within_two_se());
        for shift in [-0.125, 0.125] {
            let mut a = rows(0., true, shift);
            assert!(!a.within_two_se());
            a.rows[1].1.nll_b = 1. - shift;
            assert_eq!(a.nll_shift(), (0., 0.125));
            assert!(a.within_two_se());
        }
        assert!(!rows(0., true, f64::NAN).within_two_se());
    }
}
