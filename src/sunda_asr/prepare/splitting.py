"""Splitting: speaker -> fold/split -> splits.csv"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


from sunda_asr.common.io import (
    read_csv,
    read_yaml,
    write_csv
)
from sunda_asr.common.paths import CONFIGS_DIR, DATA_PROCESSED 

SPLIT_COLUMNS = [
    "utt_id",
    "split"
]

DEFAULT_SPLITTING_CONFIG: dict[str, Any] = {
    "seed": 42,
    "ratios": {
        "train": 0.8,
        "val": 0.1,
        "test": 0.1
    },
    "stratify_by": ["corpus", "gender"],
    "min_speakers_per_split": 1
}

def assign_speaker_splits(df: pd.DataFrame, 
          ratios: dict[str, float],
          seed: int,
          stratify_by: list[str],
          min_speakers_per_split: int
) -> pd.DataFrame:
    """Melakukan splitting berdasarkan konfigurasi yang ditentukan."""
    speaker_df = (
        df.groupby("speaker", as_index=False).agg({col: "first" for col in stratify_by}) # Ambil hanya speaker pertama dan gender pertama untuk represntasi satu bucket.
    )

    rng = np.random.default_rng(seed)
    speaker_to_split: dict[str, str] = {}

    for _, group in speaker_df.groupby(stratify_by, sort=True):
        speakers = rng.permutation(group["speaker"].to_numpy())

        n = len(speakers)
        n_val = max(min_speakers_per_split, int(round(n * ratios["val"])))
        n_test = max(min_speakers_per_split, int(round(n * ratios["test"])))
        n_train = n - n_val - n_test
        assert n_train >= min_speakers_per_split

        for spk in speakers[:n_train]:
            speaker_to_split[spk] = "train"
        for spk in speakers[n_train : n_train + n_val]:
            speaker_to_split[spk] = "val"
        for spk in speakers[n_train + n_val :]:
            speaker_to_split[spk] = "test"

    out = df.copy()
    out["split"] = out["speaker"].map(speaker_to_split)
    assert out["split"].isna().sum() == 0, "Terdapat pembicara yang tidak di assign ke split yang ditentukan."
    return out[SPLIT_COLUMNS]

def run_splitting(config_path: Path | None = None, force: bool = False) -> Path:
    """Mengeksekusi splitting dengan file konfigurasi setelan sendiri atau prepare.yaml yang akan fallback ke DEFAULT_SPLITTING_CONFIG jika tidak ditemukan keduanya."""
    out_split = DATA_PROCESSED / "splits.csv"
    if out_split.exists() and not force:
        print(f"[splitting] {out_split} ditemukan, proses diberhentikan.")
        return out_split

    cfg = dict(DEFAULT_SPLITTING_CONFIG)
    cfg_file = config_path or (CONFIGS_DIR / "prepare.yaml")
    if cfg_file.exists():
        yaml_data = read_yaml(cfg_file)
        cfg.update(yaml_data.get("splitting", {}))
    print(f"[splitting] konfigurasi: {cfg}")
    assert sum(cfg["ratios"].values()) - 1.0 < 1e-6, "Hasil penjumlahan rasio tidak valid (jumlah harus 1.0)"

    manifest = read_csv( DATA_PROCESSED / "manifest.csv")
    split_df = assign_speaker_splits(manifest, **cfg)

    write_csv(split_df, out_split)

    print(f"[splitting] Selesai.")

if __name__ == "__main__":
    run_splitting(force=True)