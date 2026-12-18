//! How many drafts a round makes and verifies (TODO S1): one type instead of a draft count plus an
//! optional margin pair.

use super::*;

/// Depth policy of [`Config`]. Whatever it picks, every draft that is used is verified by the trunk, so
/// the produced tokens do not depend on it; it only trades draft and window cost against acceptance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Depth {
    /// Plain decoding: no MTP at all.
    Off,
    /// `n` drafts every round, all verified (1 ..= `MAX_COLS - 1`).
    Fixed(usize),
    /// Two drafts; the second is verified only when the top-2 logit margins of draft 1 and draft 2 reach
    /// `[m1, m2]`, else the round verifies draft 1 alone (TODO 6.6).
    Margins([f32; 2]),
    /// Three drafts with the same rule one stage further (TODO S2): draft 2 is verified when the margins
    /// of drafts 1 and 2 reach `m1`, `m2`; draft 3 when, in addition, draft 3's reaches `m3`.
    Margins3([f32; 3]),
    /// [`Depth::Margins`] with the online cap of [`Ctrl`]: a position whose measured acceptance falls
    /// under its floor stops being drafted. Same tokens either way; only the cost follows.
    MarginsA([f32; 2]),
    /// [`Depth::Margins3`] with the same online cap.
    Margins3A([f32; 3]),
}

impl Depth {
    /// The serving default (B7: best on every workload at today's costs).
    pub const SERVING: Depth = Depth::Margins([0.5, 1.0]);
    /// What runs when a policy cannot be used: two drafts, both verified.
    pub const FALLBACK: Depth = Depth::Fixed(2);

    /// `n` drafts every round; 0 = [`Depth::Off`].
    pub fn fixed(n: usize) -> Depth {
        if n == 0 { Depth::Off } else { Depth::Fixed(n) }
    }

    /// From the command-line pair `--spec n` + `--margins m1,m2[,m3]`: two thresholds gate two drafts,
    /// three gate three; any other combination ignores the margins (as before this type existed).
    pub fn from_parts(n: usize, margins: Option<&[f32]>) -> Depth {
        match (n, margins) {
            (2, Some(&[a, b])) => Depth::Margins([a, b]),
            (3, Some(&[a, b, c])) => Depth::Margins3([a, b, c]),
            _ => Depth::fixed(n),
        }
    }

    /// Drafts the MTP head makes per round (0 = plain decoding).
    pub fn drafts(self) -> usize {
        match self {
            Depth::Off => 0,
            Depth::Fixed(n) => n,
            Depth::Margins(_) | Depth::MarginsA(_) => 2,
            Depth::Margins3(_) | Depth::Margins3A(_) => 3,
        }
    }

    /// The margin thresholds, if any (one per draft).
    pub fn margins(self) -> Option<Vec<f32>> {
        match self {
            Depth::Margins(m) | Depth::MarginsA(m) => Some(m.to_vec()),
            Depth::Margins3(m) | Depth::Margins3A(m) => Some(m.to_vec()),
            _ => None,
        }
    }

    /// The policy with the online depth cap ([`Ctrl`]) turned on, or off again (`false`); the plain
    /// policies are returned as they are.
    pub fn adaptive(self, on: bool) -> Depth {
        match (self, on) {
            (Depth::Margins(m), true) => Depth::MarginsA(m),
            (Depth::Margins3(m), true) => Depth::Margins3A(m),
            (Depth::MarginsA(m), false) => Depth::Margins(m),
            (Depth::Margins3A(m), false) => Depth::Margins3(m),
            (d, _) => d,
        }
    }

    /// Whether the online cap decides how deep a round drafts on top of the margins.
    pub fn is_adaptive(self) -> bool {
        matches!(self, Depth::MarginsA(_) | Depth::Margins3A(_))
    }

    /// Drafts of this round to verify, given the margins of the drafts made (as many as were made:
    /// fewer than [`Depth::drafts`] near the end of the generation or the context).
    pub fn verify(self, margins: &[f32]) -> usize {
        let t: &[f32] = match &self {
            Depth::Margins(t) | Depth::MarginsA(t) => t,
            Depth::Margins3(t) | Depth::Margins3A(t) => t,
            _ => return margins.len(),
        };
        // draft j (j ≥ 1) is verified while the margins of drafts 0 ..= j all reach their thresholds
        let mut n = margins.len().min(1);
        while n < margins.len() && (0..=n).all(|i| margins[i] >= t[i]) {
            n += 1;
        }
        n
    }

    /// Panics unless the policy fits the window.
    pub(super) fn check(self) {
        assert!(
            self.drafts() < MAX_COLS && self != Depth::Fixed(0),
            "{self:?}: 1 ≤ drafts ≤ {}",
            MAX_COLS - 1
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policies() {
        assert_eq!(Depth::fixed(0), Depth::Off);
        assert_eq!(Depth::from_parts(2, Some(&[0.5, 1.0])), Depth::SERVING);
        assert_eq!(Depth::from_parts(3, Some(&[0.5, 1.0])), Depth::Fixed(3));
        assert_eq!(
            Depth::from_parts(3, Some(&[0.5, 1.0, 2.0])),
            Depth::Margins3([0.5, 1.0, 2.0])
        );
        assert_eq!(Depth::from_parts(2, None), Depth::FALLBACK);
        assert_eq!(Depth::from_parts(0, Some(&[0.5, 1.0])), Depth::Off);
        assert_eq!(
            [Depth::Off, Depth::Fixed(3), Depth::SERVING].map(Depth::drafts),
            [0, 3, 2]
        );
        let m = Depth::SERVING;
        // both margins reached: two; either one short: one
        assert_eq!(m.verify(&[0.5, 1.0]), 2);
        assert_eq!(m.verify(&[0.4, 9.0]), 1);
        assert_eq!(m.verify(&[9.0, 0.9]), 1);
        // fewer drafts made (end of generation / context): all of them
        assert_eq!(m.verify(&[0.1]), 1);
        assert_eq!(m.verify(&[]), 0);
        assert_eq!(Depth::Fixed(3).verify(&[0.0, 0.0, 0.0]), 3);
        assert_eq!(m.margins(), Some(vec![0.5, 1.0]));
        assert_eq!(Depth::Fixed(2).margins(), None);
        // three stages: each needs all margins before it
        let m3 = Depth::Margins3([0.5, 1.0, 2.0]);
        assert_eq!(m3.drafts(), 3);
        assert_eq!(m3.verify(&[0.5, 1.0, 2.0]), 3);
        assert_eq!(m3.verify(&[0.5, 1.0, 1.9]), 2);
        assert_eq!(m3.verify(&[0.5, 0.9, 9.0]), 1);
        assert_eq!(m3.verify(&[0.4, 9.0, 9.0]), 1);
        assert_eq!(m3.verify(&[0.5, 1.0]), 2);
        // the two-stage rule is the three-stage rule cut at two drafts
        for a in [0.0f32, 0.5, 2.0] {
            for b in [0.0f32, 1.0, 3.0] {
                assert_eq!(m.verify(&[a, b]), m3.verify(&[a, b]));
            }
        }
        // the adaptive twin gates exactly like its plain one and converts back
        let ma = Depth::MarginsA([0.5, 1.0]);
        let m3a = Depth::Margins3A([0.5, 1.0, 2.0]);
        assert!(ma.is_adaptive() && m3a.is_adaptive());
        assert!(!m.is_adaptive());
        assert_eq!(ma.drafts(), 2);
        assert_eq!(m3a.drafts(), 3);
        assert_eq!(ma.verify(&[0.5, 1.0]), 2);
        assert_eq!(ma.verify(&[0.4, 9.0]), 1);
        assert_eq!(m3a.verify(&[0.5, 1.0, 1.9]), 2);
        assert_eq!(ma.margins(), m.margins());
        assert_eq!(ma.adaptive(true), ma);
        assert_eq!(ma.adaptive(false), Depth::SERVING);
        assert_eq!(m3a.adaptive(false), Depth::Margins3([0.5, 1.0, 2.0]));
        assert!(!Depth::Fixed(2).adaptive(true).is_adaptive());
        assert!(!Depth::Off.adaptive(true).is_adaptive());
    }
}
