from tempfile import TemporaryDirectory

from setuptools import setup
from setuptools.command.build import build


class IsolatedBuild(build):
    def finalize_options(self):
        self._temporary_build = TemporaryDirectory(prefix="phca-build-")
        self.build_base = self._temporary_build.name
        super().finalize_options()


setup(cmdclass={"build": IsolatedBuild})
