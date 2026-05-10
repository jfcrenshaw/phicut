"""Utilities for generating mock galaxy catalogs for testing and examples.

The :func:`make_mock_catalog` function creates a small synthetic dataset
with realistic LSST-like photometry and binary labels based on a known
Lyman-break color cut.
It is intended for use in unit tests, integration tests, and example notebooks.
"""

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from phicut.photometry.asinh_mags import compute_asinh_mags, mags_to_colors

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

N_BANDS = 6  # u, g, r, i, z, y

# LSST Year-1 5σ limiting AB magnitudes (u, g, r, i, z, y)
_DEPTH_5SIG_AB = jnp.array([24.4, 25.7, 25.8, 25.3, 24.5, 23.6])

# Corresponding 1σ noise levels in maggies
_SIGMA1_MAGGY = 10.0 ** (-_DEPTH_5SIG_AB / 2.5) / 5.0


class MockCatalog(NamedTuple):
    """Output of :func:`make_mock_catalog`.

    Attributes
    ----------
    maggies : jnp.ndarray
        Shape (N, B). Noisy observed fluxes in maggies.
    maggy_errors : jnp.ndarray
        Shape (N, B). Per-galaxy 1σ noise (uniform across the sample).
    true_maggies : jnp.ndarray
        Shape (N, B). Noise-free true fluxes.
    labels : jnp.ndarray
        Shape (N,). Binary labels (1 = selected, 0 = not selected),
        derived from a hard cut on the noise-free asinh-magnitude colors.
    true_weights : jnp.ndarray
        Shape (K, C). Ground-truth face normals of the selection polyhedron
        (C = B-1 colors).
    true_biases : jnp.ndarray
        Shape (K,). Ground-truth face offsets.
    """

    maggies: jnp.ndarray
    maggy_errors: jnp.ndarray
    true_maggies: jnp.ndarray
    labels: jnp.ndarray
    true_weights: jnp.ndarray
    true_biases: jnp.ndarray


def make_mock_catalog(n_galaxies: int = 200, *, seed: int = 0) -> MockCatalog:
    """Generate a mock catalog with LSST-like 6-band photometry.

    Roughly half the galaxies are drawn from an LBG-like locus (bright in
    griz, faint in u) and the other half from a general blue-galaxy
    population.
    Labels are assigned by a hard two-face cut in Pogson (u-g, g-r) space,
    representing a Lyman-break selection.

    Parameters
    ----------
    n_galaxies : int
        Number of galaxies to generate.
    seed : int
        Random seed.

    Returns
    -------
    MockCatalog
    """
    key = jax.random.PRNGKey(seed)
    k_lbg, k_bg, k_r, k_noise = jax.random.split(key, 4)

    n_lbg = n_galaxies // 2
    n_bg = n_galaxies - n_lbg

    # True Pogson colors (u-g, g-r, r-i, i-z, z-y) per population.
    # LBG-like: very red u-g (Lyman break), blue g-r.
    mean_lbg = jnp.array([2.0, 0.0, 0.0, 0.0, 0.0])
    # General blue galaxy: moderate colors throughout.
    mean_bg = jnp.array([0.8, 0.8, 0.3, 0.15, 0.08])

    colors_lbg = mean_lbg + 0.25 * jax.random.normal(k_lbg, (n_lbg, N_BANDS - 1))
    colors_bg = mean_bg + 0.25 * jax.random.normal(k_bg, (n_bg, N_BANDS - 1))
    true_colors = jnp.concatenate([colors_lbg, colors_bg], axis=0)  # (N, 5)

    # Reconstruct 6-band maggies from Pogson colors and an r-band anchor.
    # Color c_k = m_k - m_{k+1}  =>  f_{k+1} = f_k * 10^(c_k / 2.5).
    r_mag = 24.5 + jax.random.uniform(k_r, (n_galaxies,), minval=-0.5, maxval=0.5)
    r_maggy = 10.0 ** (-r_mag / 2.5)

    # Build fluxes band by band, working outward from r.
    bands = [None] * N_BANDS
    bands[2] = r_maggy
    bands[1] = bands[2] / 10.0 ** (true_colors[:, 1] / 2.5)  # g from r
    bands[0] = bands[1] / 10.0 ** (true_colors[:, 0] / 2.5)  # u from g
    bands[3] = bands[2] * 10.0 ** (true_colors[:, 2] / 2.5)  # i from r
    bands[4] = bands[3] * 10.0 ** (true_colors[:, 3] / 2.5)  # z from i
    bands[5] = bands[4] * 10.0 ** (true_colors[:, 4] / 2.5)  # y from z
    true_maggies = jnp.stack(bands, axis=-1)  # (N, 6)

    # Add Gaussian noise at uniform LSST Y1 depth.
    sigma1 = _SIGMA1_MAGGY  # (6,)
    maggy_errors = jnp.broadcast_to(sigma1, (n_galaxies, N_BANDS))
    maggies = true_maggies + sigma1 * jax.random.normal(k_noise, (n_galaxies, N_BANDS))

    # Ground-truth 3-face LBG selection in asinh-magnitude (u-g, g-r) space
    #   Face 0: u-g > 0.70  =>  w=[1,0,0,0,0], b=-0.70
    #   Face 1: g-r < 0.5   =>  w=[0,-1,0,0,0], b=0.5
    #   Face 2: (u-g) > 1.8(g-r) + 0.25  =>  w=[1,-1.8,0,0,0], b=-0.25
    true_weights = jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0],
            [1.0, -1.8, 0.0, 0.0, 0.0],
        ]
    )  # (3, 5)
    true_biases = jnp.array([-0.7, 0.5, -0.25])  # (3,)

    # Hard labels on noise-free asinh-magnitude colors.
    # Using _SIGMA1_MAGGY as the softening so the coordinate system matches
    # what phicut uses at runtime.
    true_asinh_mags = compute_asinh_mags(true_maggies, _SIGMA1_MAGGY)
    true_asinh_colors = mags_to_colors(true_asinh_mags)
    h = true_asinh_colors @ true_weights.T + true_biases
    labels = jnp.prod(h >= 0, axis=1).astype(float)

    return MockCatalog(
        maggies=maggies,
        maggy_errors=maggy_errors,
        true_maggies=true_maggies,
        labels=labels,
        true_weights=true_weights,
        true_biases=true_biases,
    )


_INF = float("inf")


def _halfspace_t_interval(
    px: float,
    py: float,
    dx: float,
    dy: float,
    wx: float,
    wy: float,
    b: float,
) -> tuple[float, float]:
    """t-interval on the parametric line (px+t·dx, py+t·dy) satisfying w·x+b ≥ 0."""
    a = wx * dx + wy * dy
    c = wx * px + wy * py + b
    if abs(a) < 1e-12:
        return (-_INF, _INF) if c >= -1e-12 else (_INF, -_INF)
    t_bound = -c / a
    return (t_bound, _INF) if a > 0 else (-_INF, t_bound)


def _intersect_intervals(
    intervals: list[tuple[float, float]],
) -> tuple[float, float] | None:
    """Intersect a list of (lo, hi) intervals; return None if the result is empty."""
    lo, hi = -_INF, _INF
    for a, b in intervals:
        lo = max(lo, a)
        hi = min(hi, b)
    return (lo, hi) if lo < hi else None


def plot_selection_boundary(
    weights: jnp.ndarray,
    biases: jnp.ndarray,
    ax: plt.Axes,
    *,
    color_indices: tuple[int, int] = (1, 0),
    AND: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    **line_kwargs,
) -> None:
    """Plot the boundary lines of a polyhedral selection region.

    For each face k of the polyhedron w_k · c + b_k = 0, draws the segment
    of the boundary that lies within the current (or specified) axis limits,
    projected onto the two color dimensions given by ``color_indices``.

    Does not import matplotlib; all drawing is done via axis object methods.

    Parameters
    ----------
    weights : array-like
        Shape (K, C). Face normals.
    biases : array-like
        Shape (K,). Face offsets.
    ax : matplotlib.axes.Axes or compatible
        Axis object on which to draw.
        Must expose ``ax.plot``, ``ax.get_xlim``, and ``ax.get_ylim``.
    color_indices : tuple[int, int]
        Indices ``(xi, yi)`` of the color dimensions to plot on the x and y
        axes respectively.
        Default ``(1, 0)`` corresponds to x = g-r, y = u-g, which is the
        standard LBG color-color diagram orientation.
    AND : bool
        If True, draw only the outlines of the AND region.
        If False, plot full extent of each face.
    xlim : tuple[float, float] or None
        x-axis range for clipping.
        Defaults to ``ax.get_xlim()``.
    ylim : tuple[float, float] or None
        y-axis range for clipping.
        Defaults to ``ax.get_ylim()``.
    **line_kwargs
        Keyword arguments forwarded to ``ax.plot`` (e.g. ``color``, ``ls``).
    """
    xi, yi = color_indices

    if xlim is None:
        xlim = ax.get_xlim()
    if ylim is None:
        ylim = ax.get_ylim()

    weights = jnp.asarray(weights)
    biases = jnp.asarray(biases)

    # Half-spaces defining the plot box.
    box = [
        (1.0, 0.0, -xlim[0]),  # x >= xlim[0]
        (-1.0, 0.0, xlim[1]),  # x <= xlim[1]
        (0.0, 1.0, -ylim[0]),  # y >= ylim[0]
        (0.0, -1.0, ylim[1]),  # y <= ylim[1]
    ]

    for k in range(weights.shape[0]):
        wx = float(weights[k, xi])
        wy = float(weights[k, yi])
        bk = float(biases[k])

        if abs(wx) < 1e-12 and abs(wy) < 1e-12:
            continue  # degenerate face

        # Direction along the boundary line and a reference point on it.
        dx, dy = wy, -wx
        px = 0.0 if abs(wy) >= abs(wx) else -bk / wx
        py = (-bk / wy) if abs(wy) >= abs(wx) else 0.0

        # Collect half-space constraints on the t parameter.
        intervals: list[tuple[float, float]] = [
            _halfspace_t_interval(px, py, dx, dy, *hs) for hs in box
        ]
        if AND:
            for j in range(weights.shape[0]):
                if j == k:
                    continue
                wxj = float(weights[j, xi])
                wyj = float(weights[j, yi])
                bj = float(biases[j])
                intervals.append(_halfspace_t_interval(px, py, dx, dy, wxj, wyj, bj))

        seg = _intersect_intervals(intervals)
        if seg is None:
            continue

        t0, t1 = seg
        ax.plot(
            [px + t0 * dx, px + t1 * dx],
            [py + t0 * dy, py + t1 * dy],
            **line_kwargs,
        )
