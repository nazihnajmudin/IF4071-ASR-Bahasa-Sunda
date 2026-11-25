"""EDA: data/formatted -> pencarian titik dbfs pas untuk variant -> output/eda"""

import pandas as pd
import librosa
import numpy as np

from pathlib import Path

from sunda_asr.common.io import (
    read_csv,
    read_audio,
    write_csv,
    remove_dir,
)
from sunda_asr.common.paths import DATA_FORMATTED, OUTPUT_EDA
from sunda_asr.prepare.variants import vad

SUMMARY_TABLE = [
    "utt_id",
    "corpus",
    "speaker",
    "gender",
    "duration",
    "text",
    "word_len",
    "char_len",
    *[f"mean_mfcc{i:02d}" for i in range(13)],
    "rms",
    "rms_dbfs",
    "peak_dbfs",
    "crest_factor",
    "vad_rms",
    "vad_rms_dbfs",
    "vad_peak_dbfs",
    "vad_crest_factor"
]

SUMMARY_REPORT_COLUMNS = [       
    "raw_rms_dbfs_median",
    "vad_rms_dbfs_p10",
    "vad_rms_dbfs_median",
    "vad_rms_dbfs_p90",
    "vad_peak_dbfs_p90",
    "vad_crest_factor_median",
    "vad_crest_factor_p90"
]

def compute_statistical(row: pd.Series) -> dict[str, any]:
    """Melakukan perhitungan terkait fitur-fitur statistikal untuk masing-masing korpus"""

    # Teks
    text = str(row["text"] if pd.notna(row["text"]) else "").split()
    word_len = len(text)
    char_len = len("".join(text))

    # Fitur suara
    raw_waveform, sr = read_audio(DATA_FORMATTED / "audio" / row["audio_path"])
    if raw_waveform.size == 0:
        mfcc_dict = {f"mean_mfcc{i:02d}": 0.0 for i in range(13)}
        rms = 0.0
        rms_dbfs = -160.0
        peak_dbfs = -160.0
        crest_factor = 0.0
        vad_rms = 0.0
        vad_rms_dbfs = -160.0
        vad_peak_dbfs = -160.0
        vad_crest_factor = 0.0 
    else:
        vad_waveform = vad(raw_waveform, sr)
        # mfcc
        mfcc_means = librosa.feature.mfcc(y=raw_waveform, sr=sr, n_mfcc=13).mean(axis=1)
        mfcc_dict = {f"mean_mfcc{i:02d}": float(val) for i, val in enumerate(mfcc_means)}

        # dbfs
        rms = np.sqrt(np.mean(np.square(raw_waveform)) + 1e-8)
        rms_dbfs = 20 * np.log10(rms)
        peak_dbfs = 20 * np.log10(max(np.max(np.abs(raw_waveform)), 1e-8))
        crest_factor = peak_dbfs - rms_dbfs

        # vad trimmed waveform dbfs
        vad_rms = np.sqrt(np.mean(np.square(vad_waveform)) + 1e-8)
        vad_rms_dbfs = 20 * np.log10(vad_rms)
        vad_peak_dbfs = 20 * np.log10(max(np.max(np.abs(vad_waveform)), 1e-8))
        vad_crest_factor = vad_peak_dbfs - vad_rms_dbfs

    return {
        "utt_id": row["utt_id"],
        "corpus": row["corpus"],
        "speaker": row["speaker"],
        "gender": row["gender"],
        "duration": row["duration"],
        "text": row["text"],
        "word_len": word_len,
        "char_len": char_len,
        **mfcc_dict,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "crest_factor": crest_factor,
        "vad_rms": vad_rms,
        "vad_rms_dbfs": vad_rms_dbfs,
        "vad_peak_dbfs": vad_peak_dbfs,
        "vad_crest_factor": vad_crest_factor
    }

def compute_analysis() -> Path:
    """Membuat plotting dan perhitungan agregat untuk tujuan analisis dbfs."""
    summary_df = read_csv(OUTPUT_EDA / "eda_summary.csv")
    out_analysis = OUTPUT_EDA / "analysis_eda.csv"

    rows: list[dict] = [{
        "raw_rms_dbfs_median": summary_df["rms_dbfs"].median(axis=0),
        "vad_rms_dbfs_p10": summary_df["vad_rms_dbfs"].quantile(0.10),
        "vad_rms_dbfs_median": summary_df["vad_rms_dbfs"].median(axis=0),
        "vad_rms_dbfs_p90": summary_df["vad_rms_dbfs"].quantile(0.90),
        "vad_peak_dbfs_p90": summary_df["vad_peak_dbfs"].quantile(0.90),
        "vad_crest_factor_median": summary_df["vad_crest_factor"].median(axis=0),
        "vad_crest_factor_p90": summary_df["vad_crest_factor"].quantile(0.90)
    }]

    df = pd.DataFrame(rows, columns=SUMMARY_REPORT_COLUMNS)
    write_csv(df, out_analysis)

    return out_analysis


def run_eda(force: bool = False) -> Path:
    """Melakukan eksekusi EDA."""
    eda_summary_path = OUTPUT_EDA / "eda_summary.csv"

    if eda_summary_path.exists() and not force:
        print(f"[eda] EDA diberhentikan, {eda_summary_path} ditemukan")
        return eda_summary_path

    if force and eda_summary_path.exists():
        print(f"[eda] EDA sudah ada, {eda_summary_path} dihapus.")
        remove_dir(OUTPUT_EDA)

    manifest_df = read_csv(DATA_FORMATTED / "manifest.csv")

    print("[eda] Memulai proses perhitungan fitur masing-masing audio.")
    rows: list[dict] = []
    for _, row in manifest_df.iterrows():
        results = compute_statistical(row)
        rows.append(results)

    df = pd.DataFrame(rows, columns=SUMMARY_TABLE)
    write_csv(df, OUTPUT_EDA / "eda_summary.csv")

    analysis_out_path = compute_analysis()
    print(f"[eda] Proses selesai, hasil EDA tersimpan pada {eda_summary_path}.")
    print(f"[eda] Proses analisis selesai, hasil analisis dbfs tersimpan pada {analysis_out_path}")
    return eda_summary_path

if __name__ == "__main__":
    run_eda(True)
