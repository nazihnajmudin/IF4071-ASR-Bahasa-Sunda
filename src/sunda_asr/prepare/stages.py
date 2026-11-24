"""Stages: RESTART + CLEAR untuk clone -> raw -> formatted -> processed"""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

from sunda_asr.common.paths import CONFIGS_DIR
from sunda_asr.prepare.cleaning import run_cleaning
from sunda_asr.prepare.download import run_download
from sunda_asr.prepare.formatting import run_formatting
from sunda_asr.prepare.splitting import run_splitting

STAGE_ORDER = ["download", "formatting", "cleaning", "spltting"]

# def _build_registry() -> dict[str, Callable[[Path | None, bool], Path]]