"""Runnable examples. ``ketforge example`` lists them and ``ketforge example bell`` runs one.

Each module has a ``main()`` that prints its results and returns the main number, so
that the test suite can check it.
"""

import importlib
import pkgutil


def names() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__))


def describe(name: str) -> str:
    return (importlib.import_module(f"{__name__}.{name}").__doc__ or "").strip().splitlines()[0]


def run(name: str):
    if name not in names():
        raise ValueError(f"unknown example '{name}', choose from: {', '.join(names())}")
    return importlib.import_module(f"{__name__}.{name}").main()
