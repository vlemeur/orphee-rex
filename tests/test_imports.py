"""Import smoke test: every src/orphee package must stay importable (offline).

The module list is discovered with pkgutil, so new modules are covered
automatically.
"""

import importlib
import pkgutil

import pytest

import orphee

PACKAGES = sorted(
    m.name for m in pkgutil.walk_packages(orphee.__path__, prefix="orphee.")
) + ["orphee"]


@pytest.mark.parametrize("package", PACKAGES)
def test_package_importable(package: str) -> None:
    assert importlib.import_module(package) is not None
