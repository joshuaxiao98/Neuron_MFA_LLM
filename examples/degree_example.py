"""Illustrate Eq. (12) of Xiao et al. (ICLR 2025) with invented inputs.

The example starts from two summaries of a multifractal spectrum. It loads
no model, fits no spectrum, and reports no experimental measurements.
https://openreview.net/forum?id=nt8gBX58Kh
"""

from math import isfinite, log


def degree_of_emergence(*, initial_peak, initial_width, peak, width):
    """Compute the structural proxy E(t) using the natural logarithm.

    Each peak is the alpha coordinate at the maximum of f(alpha).
    Each width is max(alpha) - min(alpha).
    """
    if not all(isfinite(x) for x in (initial_peak, initial_width, peak, width)):
        raise ValueError("All spectrum summaries must be finite.")
    if initial_peak <= 0 or peak <= 0:
        raise ValueError("Both peak locations must be positive.")
    if initial_width <= 0 or width < 0:
        raise ValueError("The initial width must be positive and the current width nonnegative.")
    return (width / initial_width) * log(initial_peak / peak)


def main():
    baseline = dict(initial_peak=1.0, initial_width=0.4)
    print("Illustrative inputs only. No model measurements.")
    for label, peak, width in (
        ("Baseline", 1.0, 0.4),
        ("Width doubles", 1.0, 0.8),
        ("Peak shifts left", 0.8, 0.4),
        ("Both changes", 0.8, 0.8),
    ):
        score = degree_of_emergence(**baseline, peak=peak, width=width)
        print(f"{label:16}  peak={peak:.1f}  width={width:.1f}  E={score:.6f}")


if __name__ == "__main__":
    main()
