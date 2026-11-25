"""Variants: audio base -> audio/<variant>"""

from pathlib import Path

import numpy as np
from silero_vad import load_silero_vad, get_speech_timestamps

from sunda_asr.common.io import (
    read_audio,
    write_audio,
    read_csv,
    read_yaml
)
from sunda_asr.common.paths import DATA_FORMATTED, DATA_PROCESSED, CONFIGS_DIR
from sunda_asr.prepare.formatting import format_custom

DEFAULT_VARIANT_CONFIG = {
    "target_dbfs": -20
}

print("[variants] Loading model VAD (Voice Activity Detection)")
MODEL = load_silero_vad(onnx=True)

def vad(wav: np.ndarray, sr: int) -> np.ndarray:
    """Melakukan pemeriksaan VAD (voice activity detection) dengan model silero serta menggunakan threshold standar 0.5 (default) dan padding 250 ms."""
    idx_timestamp = get_speech_timestamps(wav,
                                          MODEL,
                                          sampling_rate=sr,
                                          return_seconds=False
                                          )
    if not idx_timestamp:
        return wav

    pad_sample = int(0.25 * sr)
    # Guardrail menghindari pembuangan sinyal seluruh yang mengakibatkan ukuran sinyal menjadi 0.
    start_idx = max(0, idx_timestamp[0]["start"] - pad_sample) 
    end_idx = min(pad_sample + idx_timestamp[-1]["end"], len(wav))
    return wav[start_idx:end_idx]

def normalize_rms(wav: np.ndarray, target_dbfs=-20.0) -> np.ndarray:
    """Normalisasi sinyal ke target_dbfs yang diinginkan dengan melakukan pengalian gain ke sinyal yang diproses."""
    # Konversi dbfs ke scale amplitudo untuk mencari rms target karena pembacaan berdasarkan amplitudo voltase
    # jadi gunakan power agar proses pengalian gain sesuai. 
    target_rms = 10.0 ** (target_dbfs / 20.0)
    # Persamaan RMS umum
    rms = np.sqrt(np.mean(wav ** 2) + 1e-8)
    # Melalui modifikasi persamaan aljabar untuk mendapatkan variabel pengali didapatkan rumus berikut:
    gain = min(target_rms / rms, 0.99 / (np.max(np.abs(wav)) + 1e-8))
    return (wav * gain).astype(np.float32)

def run_variant_preprocessing(config_path: Path | None = None, force: bool = False) -> Path:
    """Mengeksekusi preprocessing VAD + normalisasi RMS dengan file konfigurasi setelan sendiri atau prepare.yaml yang akan fallback ke DEFAULT_VARIANT_CONFIG jika tidak ditemukan keduanya."""
    out_variant = DATA_PROCESSED / "audio" / "vad_rms"
    if out_variant.exists() and any(out_variant.iterdir()) and not force:
        print(f"[variant] {out_variant} ditemukan, proses diberhentikan.")
        return out_variant

    cfg = dict(DEFAULT_VARIANT_CONFIG)
    cfg_file = config_path or (CONFIGS_DIR / "prepare.yaml")
    if cfg_file.exists():
        yaml_data = read_yaml(cfg_file)
        cfg.update(yaml_data.get("variant", {}))
    print(f"[variants] konfigurasi: {cfg}")

    df = read_csv(DATA_PROCESSED / "manifest.csv")
    for _, row in df.iterrows():
        rel_path = row["audio_path"]
        src_wav = DATA_FORMATTED / "audio" / rel_path
        full_waveform, sr = read_audio(src_wav)

        vad_waveform = vad(full_waveform, sr)
        final_waveform = normalize_rms(vad_waveform, cfg["target_dbfs"])

        write_audio(final_waveform, DATA_PROCESSED / "audio" / "vad_rms" / rel_path, sr)

    print(f"[variants] Melakukan pembuatan file manifest baru di {DATA_PROCESSED / "rms_vad_manifest.csv"}.")
    format_custom(DATA_PROCESSED / "rms_vad_manifest.csv")

    print(f"[variants] Selesai melakukan normalisasi audio.")
    return out_variant

if __name__ == "__main__":
    run_variant_preprocessing(force=True)