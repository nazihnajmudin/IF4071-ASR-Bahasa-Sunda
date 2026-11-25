"""Variants: audio base -> audio/<variant>"""

from pathlib import Path

import numpy as np
from silero_vad import load_silero_vad, get_speech_timestamps

from sunda_asr.common.io import (
    read_audio,
    write_audio,
    read_csv
)
from sunda_asr.common.paths import DATA_FORMATTED, DATA_PROCESSED
from sunda_asr.prepare.formatting import format_custom

print("[variant] Loading model VAD (Voice Activity Detection)")
MODEL = load_silero_vad(onnx=True)

def vad(wav: np.ndarray, sr: int) -> np.ndarray:
    """"""
    idx_timestamp = get_speech_timestamps(wav,
                                          MODEL,
                                          sampling_rate=sr,
                                          return_seconds=False
                                          )
    if not idx_timestamp:
        return wav

    pad_sample = int(0.25 * sr)
    start_idx = max(0, idx_timestamp[0]["start"] - pad_sample) 
    end_idx = min(pad_sample + idx_timestamp[-1]["end"], len(wav))
    return wav[start_idx:end_idx]

def normalize_rms(wav: np.ndarray, target_dbfs=-20.0) -> np.ndarray:
    """"""
    target_rms = 10.0 ** (target_dbfs / 20.0)
    rms = np.sqrt(np.mean(wav ** 2) + 1e-8)
    gain = min(target_rms / rms, 0.99 / (np.max(np.abs(wav)) + 1e-8))
    return (wav * gain).astype(np.float32)

def run_variant_preprocessing(force: bool = False) -> Path:
    """"""
    out_variant = DATA_PROCESSED / "audio" / "vad_rms"
    if out_variant.exists() and any(out_variant.iterdir()) and not force:
        print(f"[variant] {out_variant} ditemukan, proses diberhentikan.")
        return out_variant

    df = read_csv(DATA_PROCESSED / "manifest.csv")
    for _, row in df.iterrows():
        rel_path = row["audio_path"]
        src_wav = DATA_FORMATTED / "audio" / rel_path
        full_waveform, sr = read_audio(src_wav)

        vad_waveform = vad(full_waveform, sr)
        final_waveform = normalize_rms(vad_waveform)

        write_audio(final_waveform, DATA_PROCESSED / "audio" / "vad_rms" / rel_path, sr)

    print(f"[variant] Melakukan pembuatan file manifest baru di {DATA_PROCESSED / "rms_vad_manifest.csv"}.")
    format_custom(DATA_PROCESSED / "rms_vad_manifest.csv")

    print(f"[variant] Selesai melakukan normalisasi audio.")
    return out_variant

if __name__ == "__main__":
    run_variant_preprocessing(force=True)