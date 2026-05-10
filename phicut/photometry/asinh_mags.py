"""Asinh-magnitude (luptitude) conversion and error propagation.

All functions are pure JAX, JIT-compatible, and vmap-compatible.
The asinh magnitude system follows Lupton, Gunn & Szalay (1999).
Input fluxes are expected in maggies (AB-normalized units where an AB
magnitude of 0 corresponds to 1 maggy).
"""

import jax.numpy as jnp
import numpy as np

_LOG10 = jnp.log(jnp.array(10.0))
_SCALE = 2.5 / _LOG10  # 2.5 / ln(10)


def asinh_softening(
    maggy_errors: jnp.ndarray, *, percentile: float = 50.0
) -> jnp.ndarray:
    """Compute global per-band asinh softening parameters b_b.

    The softening b_b is set to a percentile of the per-galaxy maggy errors
    for each band.
    It is intended to be computed once from the full survey and held fixed,
    so that the asinh-magnitude coordinate system does not vary across the
    footprint.

    Parameters
    ----------
    maggy_errors : jnp.ndarray
        Shape (N, B).
        Per-galaxy, per-band maggy errors (positive values expected).
    percentile : float
        Percentile of maggy errors to use as the softening value.
        Default 50 (median).

    Returns
    -------
    jnp.ndarray
        Shape (B,).
        One softening value per band.
    """
    return jnp.array(np.percentile(maggy_errors, percentile, axis=0))


def compute_asinh_mags(maggies: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Convert maggies to asinh magnitudes.

    The transformation is:

        mu_b = -(2.5 / ln10) * [arcsinh(f_b / (2 b_b)) + ln(b_b)]

    Parameters
    ----------
    maggies : jnp.ndarray
        Shape (..., B).
        Fluxes in maggies (may be zero or negative).
    b : jnp.ndarray
        Shape (B,).
        Per-band global softening parameters.

    Returns
    -------
    jnp.ndarray
        Shape (..., B).
        Asinh magnitudes mu_b.
    """
    return -_SCALE * (jnp.arcsinh(maggies / (2.0 * b)) + jnp.log(b))


def asinh_mag_errors(
    maggies: jnp.ndarray,
    maggy_errors: jnp.ndarray,
    b: jnp.ndarray,
) -> jnp.ndarray:
    """Compute per-galaxy asinh-magnitude errors sigma_{mu,b,i}.

    Error propagation through the asinh transform:

        sigma_{mu,b,i} = (2.5 / ln10) * sigma_{f,b,i} / sqrt(f_{b,i}^2 + 4 b_b^2)

    Parameters
    ----------
    maggies : jnp.ndarray
        Shape (..., B).
    maggy_errors : jnp.ndarray
        Shape (..., B).
    b : jnp.ndarray
        Shape (B,).
        Global softening per band.

    Returns
    -------
    jnp.ndarray
        Shape (..., B).
        Per-galaxy asinh-magnitude errors.
    """
    return _SCALE * maggy_errors / jnp.sqrt(maggies**2 + 4.0 * b**2)


def mags_to_colors(asinh_mags: jnp.ndarray) -> jnp.ndarray:
    """Compute adjacent-band color differences from asinh magnitudes.

    Colors are defined as consecutive differences:
    c = (mu_0 - mu_1, mu_1 - mu_2, ..., mu_{B-2} - mu_{B-1}).

    Parameters
    ----------
    asinh_mags : jnp.ndarray
        Shape (..., B).

    Returns
    -------
    jnp.ndarray
        Shape (..., B-1).
    """
    return asinh_mags[..., :-1] - asinh_mags[..., 1:]
