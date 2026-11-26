"""IO: manifest csv, json, zip, audio, yaml"""

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from sunda_asr.common.paths import ensure_dir

TARGET_SR = 16000

def read_csv(path: Path | str) -> pd.DataFrame:
    """Membaca file dengan ekstensi .csv."""
    return pd.read_csv(path, encoding="utf-8", keep_default_na=False)

def write_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """Menulis file dengan esktensi .csv yang telah diformatkan ke bentuk DataFrame."""
    out_path = Path(path)
    ensure_dir(out_path.parent) # Membutuhkan parent karena jika ensure_dir menerima full path maka direktori yang dibuat adalah full path yang ada ekstensinya.
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path

def write_json(data: dict[str, Any], path: Path | str, indent: int = 2) -> Path:
    """Menulis file dengan ekstensi .json dengan menerima masukan dict."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    return out_path

def read_json(path: Path | str) -> dict[str, Any]:
    """Membaca file dengan ekstensi .json."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def read_yaml(path: Path | str) -> dict[str, Any]:
    """Membaca file dengan ekstensi .yaml dan mengubahnya ke format dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def read_audio(path: Path | str, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Membaca file audio dengan sample rate default sebesar 16.000."""
    waveform, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return waveform.astype(np.float32), sr

def write_audio(waveform: np.ndarray,
                path: Path | str,
                sr: int = TARGET_SR) -> Path:
    """Menulis file audio dengan sample rate default sebesar 16.000 serta kuantisasi PCM-16 bit."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    sf.write(str(out_path), waveform, samplerate=sr, subtype="PCM_16")
    return out_path

def get_audio_duration(path: Path | str) -> float:
    """Membaca informasi durasi file audio tanpa harus melakukan esktraksi kandungan audio."""
    info = sf.info(str(path))
    return float(info.duration)

def remove_dir(path: Path | str) -> None:
    """Menghapus direktori."""
    target = Path(path)
    if target.exists() and target.is_dir():
        shutil.rmtree(target)
    else:
        print(f"[io] {path} tidak ditemukan. Penghapusan tidak dilakukan.")

def touch_file(path: Path | str) -> Path:
    """Membuat sebuah file tidak berisikan sebagai penanda status selesainya suatu proses e.g. (DONE)."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    out_path.touch()
    return out_path

def save_zip(source_dir: Path | str, zip_path: Path | str) -> Path:
    """Melakukan kompresi .zip pada sebuah direktori dan disimpan ke direktori tujuan."""
    src = Path(source_dir)
    out = Path(zip_path)
    ensure_dir(out.parent)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in src.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src)) # Menghindari duplikasi direktori di dalam zip.
    return out

def extract_zip(zip_path: Path | str, extract_to: Path | str) -> Path:
    """Melakukan ekstraksi file .zip ke sebuah direktori target."""
    src = Path(zip_path)
    dest = ensure_dir(Path(extract_to)) # Tidak perlu parent, langsung target direktori.
    with zipfile.ZipFile(src, "r") as zf:
        zf.extractall(dest)
    return dest