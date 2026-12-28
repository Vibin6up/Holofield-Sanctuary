# SPDX-License-Identifier: Apache-2.0
"""Build the caregiver with the shared hero pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_marmoset_rig import parse_args
from scripts.hero_driver import run

if __name__ == "__main__":
    raise SystemExit(run(parse_args(), True))
