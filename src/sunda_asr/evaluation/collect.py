"""Collect: output/inbox -> output/runs"""

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from sunda_asr.common.io import read_csv, read_json
from sunda_asr.common.paths import DATA_PROCESSED, OUTPUT_INBOX, OUTPUT_RUNS

PREDICTION_COLUMNS: list[str] = ["run_id", "split", "decoding", "utt_id", "ref", "hyp"]


def _find_run_root(extracted: Path) -> Path:
    """Mencari folder di dalam hasil ekstraksi zip yang berisi config.json (zip bisa berisi folder bertingkat)."""
    candidates = sorted(extracted.rglob("config.json"), key=lambda p: len(p.parts))
    if not candidates:
        raise FileNotFoundError(f"config.json tidak ditemukan di dalam {extracted}")
    return candidates[0].parent


def collect_inbox(inbox_dir: Path = OUTPUT_INBOX, runs_dir: Path = OUTPUT_RUNS, overwrite: bool = False) -> pd.DataFrame:
    """Mengekstrak setiap zip di output/inbox ke output/runs/<run_id>/.

    run_id diambil dari config.json di dalam zip (fallback ke nama zip). Run yang sudah
    memiliki penanda DONE di output/runs dilewati kecuali overwrite=True.
    """
    rows: list[dict[str, Any]] = []
    for zip_path in sorted(Path(inbox_dir).glob("*.zip")):
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp)
            root = _find_run_root(Path(tmp))
            run_id = read_json(root / "config.json").get("run_id", zip_path.stem)
            dest = Path(runs_dir) / run_id
            has_done = (root / "DONE").exists()

            if (dest / "DONE").exists() and not overwrite:
                status = "skip (sudah ada)"
            else:
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(root, dest)
                status = "extracted"
        rows.append({"zip": zip_path.name, "run_id": run_id, "done": has_done, "status": status})
        print(f"[collect] {zip_path.name} -> {run_id}: {status}{'' if has_done else ' (TANPA DONE)'}")
    return pd.DataFrame(rows, columns=["zip", "run_id", "done", "status"])


def list_done_runs(runs_dir: Path = OUTPUT_RUNS) -> list[Path]:
    """Mengembalikan folder run yang lengkap (memiliki penanda DONE), terurut menurut run_id."""
    return sorted(p for p in Path(runs_dir).iterdir() if p.is_dir() and (p / "DONE").exists())


def _decoding_names(config: dict[str, Any]) -> list[str]:
    return [d["name"] for d in config.get("decoding", [])] or ["greedy"]


def _parse_prediction_name(stem: str, config: dict[str, Any]) -> tuple[str, str]:
    """Nama file prediksi: <split>.csv (satu decoding) atau <split>_<decoding>.csv (lebih dari satu)."""
    if "_" in stem:
        split, decoding = stem.split("_", 1)
        return split, decoding
    return stem, _decoding_names(config)[0]


def load_run(run_dir: Path) -> dict[str, Any]:
    """Membaca seluruh artefak satu run: config, run_info, training_metadata, history, prediksi."""
    run_dir = Path(run_dir)
    config = read_json(run_dir / "config.json")
    run: dict[str, Any] = {
        "run_id": config.get("run_id", run_dir.name),
        "dir": run_dir,
        "config": config,
        "run_info": read_json(run_dir / "run_info.json") if (run_dir / "run_info.json").exists() else {},
        "training_metadata": read_json(run_dir / "training_metadata.json") if (run_dir / "training_metadata.json").exists() else {},
        "history": pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else None,
    }
    frames = []
    for csv_path in sorted((run_dir / "predictions").glob("*.csv")):
        split, decoding = _parse_prediction_name(csv_path.stem, config)
        df = read_csv(csv_path)
        df["run_id"], df["split"], df["decoding"] = run["run_id"], split, decoding
        frames.append(df)
    run["predictions"] = pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS] if frames else pd.DataFrame(columns=PREDICTION_COLUMNS)
    return run


def load_all_runs(runs_dir: Path = OUTPUT_RUNS) -> dict[str, dict[str, Any]]:
    """Membaca semua run yang memiliki DONE. Tidak ada inferensi ulang."""
    runs = {}
    for run_dir in list_done_runs(runs_dir):
        run = load_run(run_dir)
        runs[run["run_id"]] = run
    return runs


def predictions_table(runs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Menggabungkan prediksi semua run ke satu tabel panjang: run_id, split, decoding, utt_id, ref, hyp."""
    return pd.concat([r["predictions"] for r in runs.values()], ignore_index=True)


def run_table(runs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Ringkasan konfigurasi dan lingkungan tiap run (dibaca dari config.json, bukan dari runs.yaml)."""
    rows = []
    for run_id, run in runs.items():
        conf, info, meta = run["config"], run["run_info"], run["training_metadata"]
        train, lora = conf.get("training", {}), conf.get("lora", {})
        is_ft = conf.get("type") != "zero-shot"
        hist = run["history"]
        eval_loss = hist["eval_loss"].dropna() if hist is not None and "eval_loss" in hist else pd.Series(dtype=float)
        rows.append({
            "run_id": run_id,
            "type": conf.get("type"),
            "description": conf.get("description", ""),
            "data_variant": conf.get("data_variant"),
            "learning_rate": f'{train["learning_rate"]:g}' if is_ft and "learning_rate" in train else None,
            "epochs": train.get("num_train_epochs") if is_ft else None,
            "lora_r": lora.get("r") if is_ft else None,
            "lora_alpha": lora.get("lora_alpha") if is_ft else None,
            "lora_scope": lora.get("scope") if is_ft else None,
            "decodings": ", ".join(_decoding_names(conf)),
            "trainable_params": meta.get("diagnostics", {}).get("trainable_parameters"),
            "best_checkpoint": Path(meta["best_checkpoint"]).name if meta.get("best_checkpoint") else None,
            "best_eval_loss": float(eval_loss.min()) if len(eval_loss) else None,
            "gpu": info.get("gpu", {}).get("name"),
            "duration_min": round(info["duration_sec"] / 60, 1) if "duration_sec" in info else None,
        })
    return pd.DataFrame(rows)


def load_metadata(processed_dir: Path = DATA_PROCESSED) -> pd.DataFrame:
    """Manifest + splits dari data/processed untuk analisis per speaker, korpus, topik, quality, durasi."""
    manifest = read_csv(Path(processed_dir) / "manifest.csv")
    splits = read_csv(Path(processed_dir) / "splits.csv")
    cols = ["utt_id", "corpus", "speaker", "gender", "topic", "duration", "quality", "note", "text"]
    meta = manifest[cols].merge(splits, on="utt_id", how="left")
    meta["duration"] = pd.to_numeric(meta["duration"], errors="coerce")
    return meta
