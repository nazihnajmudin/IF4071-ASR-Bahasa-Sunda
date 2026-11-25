from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import warnings

import pandas as pd

from sunda_asr.common.io import read_audio, read_csv
from sunda_asr.common.paths import DATA_PROCESSED, resolve_audio_path

Split = Literal["train", "val", "test"]
REQUIRED_COLUMNS = {"utt_id", "speaker", "text", "duration", "audio_path"}


def load_split_dataframe(split: Split, variant: str = "vad_rms", manifest_name: str = "manifest.csv", max_duration_seconds: float | None = 30.0) -> pd.DataFrame:
    manifest = read_csv(DATA_PROCESSED / manifest_name)
    splits = read_csv(DATA_PROCESSED / "splits.csv")
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"Kolom manifest hilang: {sorted(missing)}")
    if manifest.utt_id.duplicated().any() or splits.utt_id.duplicated().any():
        raise ValueError("utt_id harus unik pada manifest dan splits.csv")
    data = manifest.merge(splits, on="utt_id", how="inner", validate="one_to_one")
    if len(data) != len(manifest):
        raise ValueError("Ada utt_id manifest yang tidak mempunyai split")
    speaker_sets = {name: set(group.speaker) for name, group in data.groupby("split")}
    if any(speaker_sets.get(a, set()) & speaker_sets.get(b, set()) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise AssertionError("Split tidak speaker-independent")
    data = data.loc[data["split"] == split].copy()
    if split in {"val", "test"} and max_duration_seconds is not None:
        longest = float(data.duration.astype(float).max())
        if longest > max_duration_seconds:
            warnings.warn(f"{split} berisi audio {longest:.2f}s di atas batas train {max_duration_seconds:.2f}s; data evaluasi tidak difilter.", stacklevel=2)
    if split == "train" and max_duration_seconds is not None:
        data = data.loc[data.duration.astype(float) <= max_duration_seconds].copy()
    if data.empty:
        raise ValueError(f"Split {split!r} kosong setelah filter durasi")
    data["full_audio_path"] = data.audio_path.map(lambda rel: str(resolve_audio_path(rel, variant)))
    missing_audio = [p for p in data.full_audio_path if not Path(p).is_file()]
    if missing_audio:
        raise FileNotFoundError(f"{len(missing_audio)} audio varian {variant!r} tidak ditemukan; contoh: {missing_audio[0]}")
    return data.reset_index(drop=True)


@dataclass
class SundaASRDataset:
    frame: pd.DataFrame

    @classmethod
    def from_processed(cls, split: Split, variant: str = "vad_rms", **kwargs) -> "SundaASRDataset":
        return cls(load_split_dataframe(split, variant, **kwargs))

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        audio, sampling_rate = read_audio(row.full_audio_path)
        if audio.ndim != 1 or len(audio) == 0:
            raise ValueError(f"Audio tidak valid: {row.full_audio_path}")
        if sampling_rate != 16000:
            raise ValueError(f"Sampling rate harus 16000 Hz: {row.full_audio_path}")
        return {"utt_id": str(row.utt_id), "audio": audio, "sampling_rate": sampling_rate, "text": str(row.text)}
