"""Per-galaxy color covariance matrix construction.

All functions are pure JAX, JIT-compatible, and vmap-compatible.
"""

import jax.numpy as jnp


def color_covariance(sigma_mu: jnp.ndarray) -> jnp.ndarray:
    """Build per-galaxy tridiagonal color covariance matrices.

    Adjacent-band colors share a band, so their covariance is non-zero.
    For colors c_k = mu_k - mu_{k+1}:

        Cov(c_k, c_k)     = sigma_{mu,k}^2 + sigma_{mu,k+1}^2   (diagonal)
        Cov(c_k, c_{k+1}) = -sigma_{mu,k+1}^2                    (off-diagonal)

    Parameters
    ----------
    sigma_mu : jnp.ndarray
        Shape (N, B).
        Per-galaxy, per-band asinh-magnitude errors.

    Returns
    -------
    jnp.ndarray
        Shape (N, B-1, B-1).
        Per-galaxy color covariance matrices (symmetric, tridiagonal,
        positive definite).
    """
    var = sigma_mu**2  # (N, B)
    diag = var[..., :-1] + var[..., 1:]  # (N, B-1): sigma_k^2 + sigma_{k+1}^2
    off_diag = -var[..., 1:-1]  # (N, B-2): -sigma_{k+1}^2

    n, c = diag.shape  # N galaxies, C = B-1 colors

    # Build (N, C, C) from diagonal and first off-diagonal
    idx = jnp.arange(c)
    sigma = jnp.zeros((n, c, c))
    sigma = sigma.at[:, idx, idx].set(diag)
    sigma = sigma.at[:, idx[:-1], idx[1:]].set(off_diag)
    sigma = sigma.at[:, idx[1:], idx[:-1]].set(off_diag)
    return sigma
