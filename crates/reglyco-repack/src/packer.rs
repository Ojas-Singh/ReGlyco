//! What Stage 1 needs from a side-chain packer (LigandMPNN's, run on the
//! protein without the sugar): where it would put the anchor's side chain.

/// A mixture of von Mises components over one torsion: mean (rad),
/// concentration, and unnormalized log-weight of each component.
pub type Mixture = Vec<[f64; 3]>;

/// The packer's view of the anchor's side chain, the side chain itself hidden.
#[derive(Debug, Clone, PartialEq)]
pub struct PackerProbe {
    /// Density of χ1.
    pub chi1: Mixture,
    /// Density of the plain asparagine's χ2 (measured to OD1) given χ1 in
    /// each well of [`crate::grid::wells`].
    pub chi2: [Mixture; 3],
}

/// The packer's output for one anchor.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PackerAnchor {
    /// The χ1 and χ2 (to OD1) of the rotamer the packer chose, when it chose one.
    pub input_chi: [Option<f64>; 2],
    /// Its densities, when the packer was probed for them.
    pub probe: Option<PackerProbe>,
}

/// exp(−|x|) I₀(x): the scaled modified Bessel function of order zero
/// (Abramowitz and Stegun 9.8.1 and 9.8.2; relative error below 2e-7).
fn i0e(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.75 {
        let t = (x / 3.75).powi(2);
        (1.0 + t
            * (3.5156229
                + t * (3.0899424
                    + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813))))))
            * (-ax).exp()
    } else {
        let t = 3.75 / ax;
        (0.39894228
            + t * (0.01328592
                + t * (0.00225319
                    + t * (-0.00157565
                        + t * (0.00916281
                            + t * (-0.02057706
                                + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))))))))
            / ax.sqrt()
    }
}

/// log density of a von Mises mixture at `x`.
pub fn mixture_log_density(mixture: &[[f64; 3]], x: f64) -> f64 {
    let log_sum = |values: &[f64]| {
        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        top + values.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
    };
    let total = log_sum(&mixture.iter().map(|c| c[2]).collect::<Vec<_>>());
    log_sum(
        &mixture
            .iter()
            .map(|[mean, concentration, logit]| {
                logit - total + concentration * ((x - mean).cos() - 1.0)
                    - (2.0 * std::f64::consts::PI * i0e(*concentration)).ln()
            })
            .collect::<Vec<_>>(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scaled_bessel_function_matches_reference_values() {
        // scipy.special.i0e
        for (x, expected) in [
            (0.0, 1.0),
            (0.5, 0.6450352704),
            (2.0, 0.3085083226),
            (4.0, 0.2070019212),
            (10.0, 0.1278333372),
            (50.0, 0.0565616266),
            (886.0, 0.0134046201),
        ] {
            assert!(
                (i0e(x) - expected).abs() < 2e-7,
                "{x}: {} vs {expected}",
                i0e(x)
            );
        }
    }

    #[test]
    fn a_mixture_integrates_to_one() {
        let mixture = vec![[0.3, 4.0, 0.2], [-2.0, 12.0, -1.0], [2.5, 0.5, 0.7]];
        let n = 20_000;
        let step = 2.0 * std::f64::consts::PI / n as f64;
        let integral: f64 = (0..n)
            .map(|k| {
                mixture_log_density(&mixture, -std::f64::consts::PI + (k as f64 + 0.5) * step).exp()
                    * step
            })
            .sum();
        assert!((integral - 1.0).abs() < 1e-6, "{integral}");
    }
}
