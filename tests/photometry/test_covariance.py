"""Tests for phicut.photometry.covariance."""

import jax.numpy as jnp
import numpy as np
import pytest

from phicut.photometry import asinh_mag_errors, color_covariance
from phicut.testing import MockCatalog


@pytest.fixture
def sigma_mu(catalog: MockCatalog, b_softening):
    return asinh_mag_errors(catalog.maggies, catalog.maggy_errors, b_softening)


def test_diagonal(sigma_mu):
    """Diagonal of Sigma equals sigma_b^2 + sigma_{b+1}^2."""
    cov = color_covariance(sigma_mu)
    var = sigma_mu**2  # (N, B)
    expected_diag = var[:, :-1] + var[:, 1:]  # (N, B-1)
    for k in range(cov.shape[-1]):
        np.testing.assert_allclose(cov[:, k, k], expected_diag[:, k], rtol=1e-6)


def test_off_diagonal(sigma_mu):
    """First off-diagonal of Sigma equals -sigma_{b+1}^2."""
    cov = color_covariance(sigma_mu)
    var = sigma_mu**2  # (N, B)
    expected_off = -var[:, 1:-1]  # (N, B-2)
    n_colors = cov.shape[-1]
    for k in range(n_colors - 1):
        np.testing.assert_allclose(cov[:, k, k + 1], expected_off[:, k], rtol=1e-6)
        np.testing.assert_allclose(cov[:, k + 1, k], expected_off[:, k], rtol=1e-6)


def test_positive_definite(sigma_mu):
    """All per-galaxy covariance matrices are positive definite."""
    cov = color_covariance(sigma_mu)
    eigenvalues = jnp.linalg.eigvalsh(cov)  # (N, B-1)
    assert jnp.all(eigenvalues > 0), f"min eigenvalue: {eigenvalues.min():.2e}"


def test_symmetric(sigma_mu):
    """All per-galaxy covariance matrices are symmetric."""
    cov = color_covariance(sigma_mu)
    np.testing.assert_allclose(cov, jnp.swapaxes(cov, -1, -2), atol=1e-8)


def test_two_band_gives_scalar(catalog: MockCatalog, b_softening):
    """B=2 input yields 1x1 covariance matrix."""
    sigma_mu_2 = asinh_mag_errors(
        catalog.maggies[:, :2],
        catalog.maggy_errors[:, :2],
        b_softening[:2],
    )
    cov = color_covariance(sigma_mu_2)
    assert cov.shape == (catalog.maggies.shape[0], 1, 1)


def test_unit_errors_exact_values():
    """With all sigma_mu = 1, diagonals = 2 and off-diagonals = -1."""
    sigma_mu = jnp.ones((10, 4))  # (N=10, B=4), giving C=3 colors
    cov = color_covariance(sigma_mu)
    n_colors = 3
    for k in range(n_colors):
        np.testing.assert_allclose(cov[:, k, k], 2.0 * jnp.ones(10))
    for k in range(n_colors - 1):
        np.testing.assert_allclose(cov[:, k, k + 1], -1.0 * jnp.ones(10))
        np.testing.assert_allclose(cov[:, k + 1, k], -1.0 * jnp.ones(10))
