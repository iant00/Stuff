"""stylecast: two-stage style transfer from a draft to a spoken script."""

from .linter import lint
from .style import build_profile

__all__ = ["lint", "build_profile"]
__version__ = "0.1.0"
