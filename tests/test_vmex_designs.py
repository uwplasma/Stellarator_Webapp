"""The checks the VMEX design build applies before it publishes a number."""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "build_vmex_designs", Path(__file__).resolve().parents[1] / "scripts/build_vmex_designs.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class WithinTest(unittest.TestCase):
    def test_every_value_is_checked(self):
        self.assertTrue(build.within([1e-14, 0.0, 1e-13], 1e-13))
        for bad in (math.nan, math.inf, -1e-15, 2e-13):
            self.assertFalse(build.within([1e-14, 1e-14, bad], 1e-13), bad)
        self.assertFalse(build.within([1.0, math.inf], math.inf))


if __name__ == "__main__":
    unittest.main()
