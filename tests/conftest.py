"""Shared pytest fixtures for phicut tests."""

import jax
import pytest

from phicut.photometry import asinh_softening
from phicut.testing import MockCatalog, make_mock_catalog


@pytest.fixture(scope="session")
def rng() -> jax.Array:
    return jax.random.PRNGKey(0)


@pytest.fixture(scope="session")
def catalog() -> MockCatalog:
    return make_mock_catalog(n_galaxies=200, seed=0)


@pytest.fixture(scope="session")
def b_softening(catalog: MockCatalog):
    return asinh_softening(catalog.maggy_errors)
