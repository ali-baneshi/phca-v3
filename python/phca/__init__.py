"""Predictive Hierarchical Cognitive Architecture research prototype.

Provides a synchronous cognitive cycle, a NumPy world model, and GridWorld
experiments through the CLI. Direct library paths are experimental; the project
does not establish general intelligence or production safety.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("phca")
except PackageNotFoundError:
    __version__ = "0+unknown"
