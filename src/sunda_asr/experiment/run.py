"""Run: train -> best -> predict -> output/runs/<run_id>"""

import argparse
import importlib.metadata
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
from sunda_asr.common.io import read_csv, save_zip, touch_file, write_csv, write_json
from sunda_asr.common.paths import DATA_PROCESSED, IS_KAGGLE,  OUTPUT_RUNS, ensure_dir, get_run_dir
from sunda_asr.experiment.runs import get_run

def _get_package_version(package_name: str) -> str:
    """Mengambil versi library terpasang untuk dicatat pada run_info.json"""    
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"

def _get_gpu_info() -> dict[str, Any]:
    """Mengambil informasi GPU"""
    try:
        import torch
        
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "available" : True,
                "name" :  torch.cuda.get_device_name(0),
                "count" : torch.cuda.device_count(),
                "vram_gb": round(props.total_memory / (1024**3), 2),
            }
        return {
            "available": False,
            "name": "cpu",
            "count": 0,
            "vram_gb": 0.0
        }
    except ImportError:
        return {
            "available": False,
            "name": "torch-not-installed",
            "count": 0,
            "vram_gb": 0.0
        }

def _collect_run_info(conf: dict[str, Any], started_at: str, duration_sec: float, dry_run: bool) -> dict[str, Any]:
    """Menyusun metadata lingkungan dan durasi eksekusi untuk run_info.json"""
    return {
        "run_id": conf["run_id"],
        "account": conf["account"],
        "is_kaggle": IS_KAGGLE,
        "dry_run": dry_run,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(duration_sec, 2),
        "python": platform.python_version(),
        "gpu": _get_gpu_info(),
        "versions": {
            "torch": _get_package_version("torch"),
            "transformers": _get_package_version("transformers"),
            "peft": _get_package_version("peft"),
            "accelerate": _get_package_version("accelerate"),
            "bitsandbytes": _get_package_version("bitsandbytes"),
            "datasets": _get_package_version("datasets"),
        },
    }
    
def _resume_from_kaggle_input(run_id: str, run_dir: Path) -> bool:
    """Mencari output versi sebelumnya dari run_id di /kaggle/input/ dan menyalinkan ke run_dir dengan tidak mengoverride"""
    if not IS_KAGGLE:
        return False
    kaggle_input = Path("/kaggle/input")
    if not kaggle_input.exists():
        return False
    
    candidates: list[Path] = []
    for config_path in kaggle_input.rglob("config.json"):
        parent = config_path.parent
        if parent.name == run_id or run_id in str(parent):
            candidates.append(parent)
        
    if not candidates:
        return False
    
    src_dir = candidates[0]
    copied = 0
    
    for src_file in src_dir.rglob("*"):
        if src_file.is_file():
            relative = src_file.relative_to(src_dir)
            dest_file = run_dir / relative
            if not dest_file.exists():
                ensure_dir(dest_file.parent)
                shutil.copy2(src_file, dest_file)
                copied += 1
                
    print(f"[run] Resume dari {src_dir}: menyalin {copied} file ke {run_dir}")
    return copied > 0

def _load_split_df(conf: dict[str, Any], split: str) -> pd.DataFrame:
    """Memuat manifest + split.csv dan memfilter sesuai split."""
    manifest_path = DATA_PROCESSED / conf["manifest_file"]
    splits_path = DATA_PROCESSED / "splits.csv"
    
    manifest_df = read_csv(manifest_path)
    splits_df = read_csv(splits_path)
    
    merged = manifest_df.merge(splits_df, on="utt_id", how="inner")
    split_df = merged[merged["split"] == split].reset_index(drop=True)
    
    if split_df.empty:
        raise ValueError(
            f"Split '{split}' kosong saat digabung dari {manifest_path} dan {splits_path}"
        )
    return split_df

def _prediction_filename(split: str, decoding_conf: dict[str, Any], total_decodings: int) -> str:
    """Menentukan nama file CSV di folder predictions"""
    if total_decodings == 1:
        return f"{split}.csv"
    return f"{split}_{decoding_conf['name']}.csv"

def _run_training(conf:dict[str, Any], run_dir: Path, dry_run: bool) -> Path:
    """Menjalankan tahap fine tuning dan mengembalikan pada folder bast/."""
    best_dir = run_dir / "best"
    history_path = run_dir /  "history.csv"
    
    if dry_run:
        print(f"[run][dry-run] -> {best_dir}")
        ensure_dir(best_dir)
        touch_file(best_dir/ "adapter_placeholder.txt")
        dummy_history = pd.DataFrame(
            [
                {"epoch": 1, "train_loss": 1.85, "val_loss": 1.72},
                {"epoch": 2, "train_loss": 1.12, "val_loss": 1.25},
                {"epoch": 3, "train_loss": 0.78, "val_loss": 1.18},
            ]
        )
        write_csv(dummy_history, history_path)
        return best_dir

    try:
        from sunda_asr.modeling.trainer import train_model
    except ImportError as exc:
        raise NotImplementedError(
            "Fungsi `train_model(conf, run_dir)` belum tersedia di `sunda_asr.modeling.trainer`. "
            "Jalankan dengan `--dry-run` untuk mengetes pipeline"
        ) from exc
        
    train_model(conf=conf, run_dir=run_dir)
    return best_dir

def _run_prediction(conf: dict[str, Any],split: str, decoding_conf: dict[str, Any], adapter_dir: Path | None, out_csv: Path, dry_run: bool) -> Path:
    """Menjalankan inferensi satu split + satu konfigurasi decoding -> CSV (utt_id, ref, hyp)"""
    if dry_run:
        split_df = _load_split_df(conf, split)
        pred_df = pd.DataFrame({
            "utt_id": split_df["utt_id"],
            "ref": split_df["text"],
            "hyp": split_df["text"],
        })
        print(
            f"[run][dry-run] Simulasi prediksi split='{split}' "
            f"decoding='{decoding_conf['name']}' ({len(pred_df)} baris) -> {out_csv.name}"
        )
        return write_csv(pred_df, out_csv)

    try:
        from sunda_asr.modeling.inference import predict_split
    except ImportError as exc:
        raise NotImplementedError(
            "Fungsi `predict_split(cfg, split, decoding_cfg, adapter_dir, out_csv)` belum tersedia "
            "di `sunda_asr.modeling.inference`. Jalankan dengan `--dry-run` untuk mengetes pipeline."
    ) from exc
    
    predict_split(
        conf=conf,
        split=split,
        decoding_conf=decoding_conf,
        adapter_dir=adapter_dir,
        out_csv=out_csv
    ) 
    return out_csv

def run_experiment(run_id: str, dry_run: bool=False, make_zip: bool=False) -> Path:
    """Menjalankan satu eksperimen end-to-end dengan luaran output/runs/<run_id>/."""
    t0 = time.perf_counter()
    start_time = datetime.now(timezone.utc).isoformat()
    
    conf = get_run(run_id)
    run_dir = get_run_dir(run_id)
    done_marker = run_dir / "DONE"
    
    _resume_from_kaggle_input(run_id, run_dir)
    
    if done_marker.exists():
        print(f"[run] '{run_id}' memiliki penanda Done. Lanjut ke Eksekusi berikutnya")
        return run_dir
    
    write_json(conf, run_dir/"config.json")
    best_dir = run_dir / "best"
    is_zeroshot = conf["type"] == "zero-shot"
    
    if is_zeroshot:
        print(f"[run] '{run_id} zero-shot. Tidak melalui proses training.")
        adapter_dir : Path | None = None
    elif best_dir.exists() and any(best_dir.iterdir()):
        print(f"[run] Adapter '{best_dir}' ada. Tidak melalui proses training.")
        adapter_dir = best_dir
    else:
        print(f"[run] Memulai Training '{run_id}':")
        adapter_dir = _run_training(conf, run_dir, dry_run=dry_run)
        
    pred_dir = ensure_dir(run_dir / "predictions")
    decodings: list[dict[str, Any]] = conf["decoding"]
    
    for split in conf["splits_to_predict"]:
        for dec_conf in decodings:
            fname = _prediction_filename(split, dec_conf, len(decodings))
            out_csv = pred_dir / fname
            if out_csv.exists():
                print(f"[run] Prediksi '{fname} ada. Dilewati")
                continue
            _run_prediction(
                conf=conf,
                split=split,
                decoding_conf=dec_conf,
                adapter_dir=adapter_dir,
                out_csv=out_csv,
                dry_run=dry_run,
            )
    
    duration = time.perf_counter() - t0
    run_info = _collect_run_info(conf, start_time, duration, dry_run=dry_run)
    write_json(run_info, run_dir/ "run_info.json")
    touch_file(done_marker)
    print(f"[run] selesai '{run_id} dalam {duration:.2f}s -> {run_dir}")
    
    if make_zip:
        zip_path = OUTPUT_RUNS / f"{run_id}.zip"
        save_zip(run_dir, zip_path)
        print(f"[run] Arsip zip tersimpan di: {zip_path}")
    return run_dir

def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan satu eksperimen")
    parser.add_argument("--run_id", required=True, help="run_id dari configs/runs.yaml")
    parser.add_argument("--dry_run", action="store_true", help="Simulasi training dan prediksi tanpa memanggil model")
    parser.add_argument("--zip", action="store_true", help="Kompres output/runs/<run_id>/ menjadi <run_id>.zip")
    args = parser.parse_args()
    run_experiment(run_id=args.run_id, dry_run=args.dry_run, make_zip=args.zip)
    
if __name__ == "__main__":
    main()