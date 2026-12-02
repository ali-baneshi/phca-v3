"""Build hook: compile the wheel in a private directory.

Setuptools reuses ``build/lib`` between builds and copies whatever it finds
there into the wheel, including modules and tests that no longer exist in
``python/``. Building in a fresh temporary directory makes wheel contents a
function of the source tree only. Project metadata lives in ``pyproject.toml``.
"""

from tempfile import TemporaryDirectory

from setuptools import setup
from setuptools.command.build import build


class IsolatedBuild(build):
    def finalize_options(self):
        self._temporary_build = TemporaryDirectory(prefix="phca-build-")
        self.build_base = self._temporary_build.name
        super().finalize_options()


setup(cmdclass={"build": IsolatedBuild})
