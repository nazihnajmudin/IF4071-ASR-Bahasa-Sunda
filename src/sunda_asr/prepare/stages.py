"""Stages: RESTART + CLEAR untuk clone -> raw -> formatted -> processed"""

from collections.abc import Callable
from pathlib import Path
import time

from sunda_asr.common.io import remove_dir
from sunda_asr.common.paths import DATA_RAW, DATA_FORMATTED, DATA_PROCESSED, OUTPUT_EDA
from sunda_asr.prepare.cleaning import run_cleaning
from sunda_asr.prepare.download import run_download
from sunda_asr.prepare.formatting import run_formatting
from sunda_asr.prepare.eda import run_eda
from sunda_asr.prepare.splitting import run_splitting
from sunda_asr.prepare.variants import run_variant_preprocessing

STAGE_ORDER = {"download": DATA_RAW, 
               "formatting": DATA_FORMATTED, 
               "cleaning": DATA_PROCESSED, 
               "splitting": DATA_PROCESSED,
               "variant": DATA_PROCESSED / "audio" / "vad_rms"}
RESTART_STATES = {"raw": DATA_RAW, 
                  "formatted": DATA_FORMATTED, 
                  "processed": DATA_PROCESSED,
                  }

def _build_registry() -> dict[str, Callable[[Path | None, bool], Path]]:
    """Mendaftarkan daftar fungsi yang dapat di panggil melalui parameter yang diteruskan ke lambda."""
    return {
        "download": lambda _, force: run_download(force=force),
        "formatting": lambda _, force: run_formatting(force=force),
        "eda": lambda _, force: run_eda(force=force),
        "cleaning": lambda cfg, force: run_cleaning(config_path=cfg, force=force),
        "splitting": lambda cfg, force: run_splitting(config_path=cfg, force=force),
        "variant": lambda cfg, force: run_variant_preprocessing(config_path=cfg, force=force)
    }

def _check_restart_point_validity(restart_point: str) -> int:
    """Check validitas poin pengulangan dengan fallback ke paling awal (kloning repository)."""
    checkpoints = list(RESTART_STATES.keys())
    for checkpoint in reversed(checkpoints[: checkpoints.index(restart_point) + 1]):
        if checkpoint == "processed":
            if (RESTART_STATES[checkpoint] / "manifest.csv").exists():
                return checkpoints.index(checkpoint) + 1
            else:
                print(f"[stages] Direktori {RESTART_STATES[checkpoint]} tidak ditemukan, mundur ke tahapan sebelumnya")
                continue     
        if RESTART_STATES[checkpoint].exists() and any(RESTART_STATES[checkpoint].iterdir()):
            return checkpoints.index(checkpoint) + 1
        else:
            print(f"[stages] Direktori {RESTART_STATES[checkpoint]} tidak ditemukan, mundur ke tahapan sebelumnya")
            continue
    return 0

def run_prepare_pipeline(
        restart: str | None = None,
        restart_and_clear: bool = False,
        config_path: Path | None = None,
) -> dict[str, Path]:
    """Eksekusi pipeline pengulangan, jika restart_and_clear True maka seluruh direktori sebelum poin pengulangan akan dihapus dan dibangun kembali."""
    registry = _build_registry()

    if (restart is not None) and (restart not in RESTART_STATES):
        raise ValueError(f"Point restart tidak diketahui: {restart}. Daftar poin restart valid: {RESTART_STATES}")

    outputs: dict[str, Path] = {}
    start_idx = _check_restart_point_validity(restart) if restart is not None else 0

    stages = list(STAGE_ORDER)
    if restart_and_clear:
        for stage in stages[start_idx:]:
            time.sleep(5)
            if stage == "splitting":
                (STAGE_ORDER["splitting"] / "splits.csv").unlink(missing_ok=True)
            else:
                remove_dir(STAGE_ORDER[stage])

    for stage in stages[start_idx:]:
        outputs[stage] = registry[stage](config_path, restart_and_clear)

    return outputs    
            
if __name__ == "__main__":
    run_prepare_pipeline("processed", restart_and_clear=True)