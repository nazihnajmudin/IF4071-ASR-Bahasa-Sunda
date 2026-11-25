"""Cleaning: data/formatted -> data/processed (teks, filter quality, audio base)"""

# TODO {Normalisasi Prefix}
 
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sunda_asr.common.io import (
    read_audio,
    write_audio,
    read_csv,
    write_csv,
    read_yaml,
    write_json
)
from sunda_asr.common.paths import CONFIGS_DIR, DATA_FORMATTED, DATA_PROCESSED, OUTPUT_EDA

NUM_TO_WORDS = {
    "2020": "dua ribu dua puluh",
    "2025": "dua ribu dua puluh lima"
}

_NUM_PATTERN = re.compile(
    r"\b(" + "|".join(k for k in sorted(NUM_TO_WORDS, key=len, reverse=True)) + r")\b"
)

DEFAULT_CLEANING_CONFIG: dict[str, Any] = {
    "allowed_qualities": ["good", "acceptable"],
    "min_duration": 0.5,
    "max_duration": 20.0,
    "min_rms": 1e-4,
    "lowercase": True,
    "normalize_e_curek": True,
    "normalize_num": True
}

def normalize_text(text: str, lowercase: bool = True, normalize_e_curek: bool = True, normalize_num: bool = True) -> str:
    """Normalisasi teks transkripsi."""
    cleaned = str(text)


    if normalize_e_curek:
        decomposed = unicodedata.normalize("NFD", cleaned) # é -> e + Mn
        cleaned = "".join(c for c in decomposed if unicodedata.category(c) != "Mn") # é -> e
    if lowercase:
        cleaned = cleaned.lower()
    if normalize_num:
        cleaned = _NUM_PATTERN.sub(lambda m: NUM_TO_WORDS[m.group(0)], cleaned)

    cleaned = re.sub(r"[^\w\s-]", " ", cleaned, flags=re.UNICODE) # Merubah tanda baca menjadi " " dan mampu memahami é karena re.UNICODE
    cleaned = cleaned.replace("_", " ") 
    cleaned = cleaned.replace("-", " ") # hypen
    cleaned = re.sub(r"-{2,}", " ", cleaned) # double hypen (--)
    cleaned = re.sub(r"\s+", " ", cleaned).strip() # whitespace > 1
    return cleaned

def check_audio_valid(audio_rel_path: str, min_rms: float) -> bool:
    """Memeriksa validitas audio sesuai dengan konfigurasi pembersihan yang ditentukan."""
    wav_path = DATA_FORMATTED / "audio" / audio_rel_path
    if not wav_path.exists():
        return False
    waveform, _ = read_audio(wav_path)
    if len(waveform) == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(waveform))))
    return rms >= min_rms

def run_cleaning(config_path: Path | None = None, force: bool = False) -> Path:
    """Mengeksekusi cleaning dengan file konfigurasi setelan sendiri atau prepare.yaml yang akan fallback ke DEFAULT_CLEANING_CONFIG jika tidak ditemukan keduanya."""
    out_manifest = DATA_PROCESSED / "manifest.csv"
    if out_manifest.exists() and not force:
        print(f"[cleaning] {out_manifest} ditemukan, proses diberhentikan.")
        return out_manifest

    cfg = dict(DEFAULT_CLEANING_CONFIG)
    cfg_file = config_path or (CONFIGS_DIR / "prepare.yaml")
    if cfg_file.exists():
        yaml_data = read_yaml(cfg_file)
        cfg.update(yaml_data.get("cleaning", {}))
    print(f"[cleaning] konfigurasi: {cfg}")

    df = read_csv(DATA_FORMATTED / "manifest.csv")
    stats: dict[str, int] = {"initial_rows": len(df)}

    allowed_q = {q.strip().lower() for q in cfg["allowed_qualities"]}
    mask_quality = df["quality"].str.strip().str.lower().isin(allowed_q)
    stats["dropped_quality"] = int((~mask_quality).sum())
    df = df[mask_quality].copy()

    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0)
    mask_dur = (df["duration"] >= cfg["min_duration"]) & (df["duration"] <= cfg["max_duration"])
    stats["dropped_duration"] = int((~mask_dur).sum())
    df = df[mask_dur].copy()

    df["raw_text"] = df["text"]
    df["text"] = df["text"].apply(
        lambda t: normalize_text(t, 
            lowercase=cfg["lowercase"], 
            normalize_e_curek=cfg["normalize_e_curek"],
            normalize_num=cfg["normalize_num"]
        )
    )
    mask_text = df["text"].str.len() > 0
    stats["dropped_empty_text"] = int((~mask_text).sum())
    df = df[mask_text].copy()

    mask_audio = df["audio_path"].apply(lambda p: check_audio_valid(p, min_rms=cfg["min_rms"]))
    stats["dropped_silent_or_missing_audio"] = int((~mask_audio).sum())
    df = df[mask_audio].copy()

    # before_dedup = len(df)
    # df = df.drop_duplicates(subset=["speaker", "text"]).reset_index(drop=True)
    # stats["dropped_duplicates"] = before_dedup - len(df)
    stats["final_rows"] = len(df)

    print("[cleaning] Memindahkan audio dari direktori raw ke processed.")
    for _, row in df.iterrows():
        rel_path = row["audio_path"]
        src_wav = DATA_FORMATTED / "audio" / rel_path
        full_waveform, _ = read_audio(src_wav)
        write_audio(full_waveform, DATA_PROCESSED / "audio" / "base" / rel_path)

    write_csv(df, out_manifest)
    write_json(stats, OUTPUT_EDA / "cleaning_summary.json")

    print(f"[cleaning] Selesai. {stats["initial_rows"]} -> {stats["final_rows"]} di simpan ke {out_manifest}")
    print(f"[cleaning] Breakdown: {stats}")
    return out_manifest

if __name__ == "__main__":
    run_cleaning(force=True)
