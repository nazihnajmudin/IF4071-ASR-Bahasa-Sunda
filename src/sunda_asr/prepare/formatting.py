"""Formatting: data/raw -> data/formatted (audio per ujaran + manifest seragam)"""

from pathlib import Path

import pandas as pd

from sunda_asr.common.io import (
    TARGET_SR,
    read_audio,
    read_csv,
    remove_dir,
    write_audio,
    write_csv,
    get_audio_duration
)
from sunda_asr.common.paths import DATA_RAW, DATA_FORMATTED, DATA_PROCESSED

MANIFEST_COLUMNS = [
    "utt_id",
    "corpus",
    "speaker",
    "gender",
    "topic",
    "duration",
    "quality",
    "note",
    "text",
    "audio_path"
]

def _normalizer_gender(raw_gender: str) -> str:
    """Melakukan normalisasi reprsentasi gender."""
    val = str(raw_gender).strip().lower()
    if val in {"m", "male", "laki-laki"}:
        return "M"
    if val in {"f", "female", "perempuan"}:
        return "F"
    return str(raw_gender).strip()

def _normalize_note(raw_note: str) -> str:
    """Melakukan normalisasi catatan antara dua korpus."""
    val = str(raw_note).strip()
    return "" if val in {"", "-", "nan", "None"} else val

def format_kelompok(raw_dir: Path, out_audio_dir: Path) -> list[dict]:
    """Melakukan pengformatan berdasarkan struktur korpus kelompok."""
    meta_df = read_csv(raw_dir / "metadata" / "metadata.csv")
    ann_df = read_csv(raw_dir / "annotation" / "annotation.csv")

    meta_df["File"] = meta_df["File"].str.strip()
    ann_df["File"] = ann_df["File"].str.strip()

    merged = pd.merge(meta_df, ann_df[["File", "Annotation"]], on="File", how="inner")

    rows: list[dict] = []
    speaker_counters: dict[str, int] = {}

    for _, row in merged.iterrows():
        raw_speaker = str(row["Speaker"]).strip()
        speaker_id = f"kel_{raw_speaker}"
        speaker_counters[speaker_id] = speaker_counters.get(speaker_id, 0) + 1
        utt_id = f"kel_{raw_speaker}_{speaker_counters[speaker_id]:04d}"

        rel_src = Path(str(row["File"]).strip())
        src_wav = raw_dir / "audio" / (rel_src if len(rel_src.parts) > 1 else Path(raw_speaker) / rel_src)
        if not src_wav.exists():
            print(f"[formatting][kelompok] Warning: audio {src_wav} hilang, dilewati.")
            continue

        waveform, sr = read_audio(src_wav, target_sr=TARGET_SR)
        duration = round(len(waveform) / sr, 4)

        rel_out = Path("kelompok") / f"{utt_id}.wav"
        write_audio(waveform, out_audio_dir / rel_out, sr=TARGET_SR)

        rows.append(
            {
                "utt_id": utt_id,
                "corpus": "kelompok",
                "speaker": speaker_id,
                "gender": _normalizer_gender(row["Gender"]),
                "topic": str(row["Topic"]).strip(),
                "duration": duration,
                "quality": str(row["Quality"]).strip(),
                "note": _normalize_note(row.get("Note", "")),
                "text": str(row["Annotation"]).strip(),
                "audio_path": rel_out.as_posix() # Menghindari str(rel_out) (\) -> (/)
            }
        )

    return rows

def format_pair(raw_dir: Path, out_audio_dir: Path) -> list[dict]:
    """Melakukan pengformatan berdasarkan struktur korpus pair."""
    meta_df = read_csv(raw_dir / "metadata" / "metadata.csv")
    ann_df = read_csv(raw_dir / "annotation" / "annotation.csv")

    meta_df["File"] = meta_df["File"].str.strip()
    ann_df["File"] = ann_df["File"].str.strip()

    merged = pd.merge(ann_df, meta_df[["File", "Gender", "Quality"]], on="File", how="inner", validate="many_to_one")

    rows: list[dict] = []
    speaker_counters: dict[str, int] = {}

    for _, row in merged.iterrows():
        raw_speaker = str(row["Speaker"]).strip()
        filename = str(row["File"]).strip()
        src_wav = raw_dir / "audio" / raw_speaker / filename

        full_waveform, sr = read_audio(src_wav, target_sr=TARGET_SR)

        start_sample = int(float(row["Start"]) * sr)
        end_sample = int(float(row["End"]) * sr)
        clip = full_waveform[start_sample:end_sample]

        speaker_id = f"pair_{raw_speaker}"
        speaker_counters[speaker_id] = speaker_counters.get(speaker_id, 0) + 1
        utt_id = f"pair_{raw_speaker}_{speaker_counters[speaker_id]:04d}"

        rel_out = Path("pair") / f"{utt_id}.wav"
        write_audio(clip, out_audio_dir / rel_out, sr=TARGET_SR)

        rows.append(
            {
                "utt_id": utt_id,
                "corpus": "pair",
                "speaker": speaker_id,
                "gender": _normalizer_gender(row["Gender"]),
                "topic": str(row["Topic"]).strip(),
                "duration": round(len(clip) / sr, 4),
                "quality": str(row["Quality"]).strip(),
                "note": _normalize_note(row.get("Special_Event", "")),
                "text": str(row["Transcription"]).strip(),
                "audio_path": rel_out.as_posix() # Menghindari str(rel_out) (\) -> (/)
            }
        )

    return rows

def format_custom(out_manifest: Path) -> Path:
    """Melakukan pengformatan terhadap hasil preprocessing variant."""

    manifest_df = read_csv(DATA_PROCESSED / "manifest.csv")

    rows: list[dict] = []

    for _, row in manifest_df.iterrows():
        rel_path = row["audio_path"]
        sample_duration = get_audio_duration( DATA_PROCESSED / "audio" / "vad_rms" / rel_path)

        rows.append(
            {
                "utt_id": row["utt_id"],
                "corpus": row["corpus"],
                "speaker": row["speaker"],
                "gender": row["gender"],
                "topic": row["topic"],
                "duration": round(sample_duration, 4),
                "quality": row["quality"],
                "note": row["note"],
                "text": row["text"],
                "audio_path": rel_path
            }
        )

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    write_csv(df, out_manifest)
    return out_manifest


def run_formatting(force: bool = False) -> Path:
    """Mengeksekusi pengformatan."""
    manifest_path = DATA_FORMATTED / "manifest.csv"

    if manifest_path.exists() and not force:
        print(f"[formatting] formatting diberhentikan, {manifest_path} sudah ada.")
        return manifest_path

    if force and DATA_FORMATTED.exists():
        print(f"[formatting] formatting sudah ada, {manifest_path} dihapus.")
        remove_dir(DATA_FORMATTED)

    out_audio_dir = DATA_FORMATTED / "audio"

    print("[formatting] Memproses korpus 'kelompok'.")
    kelompok_rows = format_kelompok(DATA_RAW / "kelompok", out_audio_dir)

    print("[formatting] Memproses korpus 'pair'.")
    pair_rows = format_pair(DATA_RAW / "pair", out_audio_dir)

    df = pd.DataFrame(kelompok_rows + pair_rows, columns=MANIFEST_COLUMNS)
    write_csv(df, manifest_path)

    print(
        f"[formatting] Selesai. Berhasil menulis {len(df)} suara "
        f"(kelompok={len(kelompok_rows)}, pair={len(pair_rows)}) -> {manifest_path}"
    )
    return manifest_path

if __name__ == "__main__":
    run_formatting(force=True)