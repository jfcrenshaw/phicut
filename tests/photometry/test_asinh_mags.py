"""Tests for phicut.photometry.asinh_mags."""

import jax.numpy as jnp
import numpy as np

from phicut.photometry import (
    asinh_mag_errors,
    asinh_softening,
    compute_asinh_mags,
    mags_to_colors,
)
from phicut.testing import MockCatalog


def test_high_snr_round_trip(catalog: MockCatalog, b_softening):
    """compute_asinh_mags is invertible at high S/N via Pogson approx."""
    # At high S/N, asinh mag ≈ Pogson mag = -2.5 log10(f).
    # Round-trip: compute mags then back-convert via 10^(-m/2.5).
    # Use only the true (noise-free) maggies and high-S/N bands (g, r, i).
    f = catalog.true_maggies[:, 1:4]  # g, r, i — well-detected
    b = b_softening[1:4]
    mu = compute_asinh_mags(f, b)
    f_back = 2.0 * b * jnp.sinh(-mu / (2.5 / jnp.log(10.0)) - jnp.log(b))
    rel_err = jnp.abs(f_back - f) / f
    assert jnp.all(rel_err < 1e-5), f"max relative error: {rel_err.max():.2e}"


def test_finite_at_zero_and_negative_maggies(b_softening):
    """compute_asinh_mags returns finite values for zero and negative inputs."""
    b = b_softening
    f_zero = jnp.zeros((5, 6))
    f_neg = -jnp.ones((5, 6)) * b * 10.0
    for f in (f_zero, f_neg):
        mu = compute_asinh_mags(f, b)
        assert jnp.all(jnp.isfinite(mu))


def test_asinh_mag_errors_formula(b_softening):
    """asinh_mag_errors matches the analytic formula for a fixed case."""
    b = b_softening[:3]  # 3 bands
    f = jnp.array([[1e-10, 2e-10, 3e-10]])  # (1, 3)
    sigma_f = jnp.array([[5e-12, 8e-12, 1e-11]])  # (1, 3)

    result = asinh_mag_errors(f, sigma_f, b)

    scale = 2.5 / jnp.log(jnp.array(10.0))
    expected = scale * sigma_f / jnp.sqrt(f**2 + 4.0 * b**2)
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_high_snr_matches_pogson(catalog: MockCatalog, b_softening):
    """At high S/N, asinh mags equal Pogson mags to within 0.01 mag.

    For f >> b: arcsinh(f/(2b)) ≈ ln(2·f/(2b)) = ln(f/b) = ln(f) - ln(b),
    so mu_asinh ≈ -(2.5/ln10)·(ln(f) - ln(b) + ln(b)) = mu_pogson exactly.
    """
    f = catalog.true_maggies[:, 2]  # r band, well-detected
    b = b_softening[2:3]
    mu_asinh = compute_asinh_mags(f[:, None], b).squeeze()
    mu_pogson = -2.5 * jnp.log10(f)
    snr = f / b_softening[2]
    high_snr = snr > 10.0
    residual = jnp.abs(mu_asinh - mu_pogson)
    assert jnp.all(
        residual[high_snr] < 0.01
    ), f"max residual: {residual[high_snr].max():.4f}"


def test_mags_to_colors_shape(catalog: MockCatalog, b_softening):
    """mags_to_colors returns shape (N, B-1)."""
    mu = compute_asinh_mags(catalog.maggies, b_softening)
    colors = mags_to_colors(mu)
    n, b = catalog.maggies.shape
    assert colors.shape == (n, b - 1)


def test_mags_to_colors_values(b_softening):
    """mags_to_colors computes consecutive differences correctly."""
    mu = jnp.array([[1.0, 2.0, 3.0, 4.0]])  # (1, 4)
    colors = mags_to_colors(mu)
    expected = jnp.array([[-1.0, -1.0, -1.0]])
    np.testing.assert_allclose(colors, expected)


def test_asinh_softening_shape(catalog: MockCatalog):
    """asinh_softening returns shape (B,)."""
    b = asinh_softening(catalog.maggy_errors)
    assert b.shape == (catalog.maggy_errors.shape[1],)


def test_asinh_softening_positive(catalog: MockCatalog):
    """Softening values are positive."""
    b = asinh_softening(catalog.maggy_errors)
    assert jnp.all(b > 0)
