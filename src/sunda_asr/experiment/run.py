"""Run: train -> best -> predict -> output/runs/<run_id>"""

import argparse
import gc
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

def _find_latest_checkpoint(run_dir: Path) -> str | None:
    """Mencari subfolder checkpoints/checkpoint-<step> terbaru untuk training"""
    checkpoint_root = run_dir / "checkpoints"
    if not checkpoint_root.exists():
        return None
    checkpoints = [p for p in checkpoint_root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")]
    if not checkpoints:
        return None

    def _step_num(p: Path) -> int:
        try:
            return int(p.name.split("-")[-1])
        except ValueError:
            return -1
    
    latest = max(checkpoints, key=_step_num)
    return str(latest)

def _prediction_filename(split: str, decoding_conf: dict[str, Any], total_decodings: int) -> str:
    """Menentukan nama file CSV di folder predictions"""
    if total_decodings == 1:
        return f"{split}.csv"
    return f"{split}_{decoding_conf['name']}.csv"

def _clear_cuda() -> None:
    """Membersihkan cuda pada environment Kaggle"""
    gc.collect()
    try:
        import torch
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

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

    from sunda_asr.modeling.collator import Qwen2AudioTrainingCollator
    from sunda_asr.modeling.dataset import SundaASRDataset
    from sunda_asr.modeling.loader import attach_lora, load_base_model
    from sunda_asr.modeling.prompt import TRANSCRIPTION_INSTRUCTION
    from sunda_asr.modeling.trainer import train_lora
    
    instruction = conf.get("instruction") or TRANSCRIPTION_INSTRUCTION
    max_dur = conf.get("max_duration_seconds", 30.0)
    
    train_ds = SundaASRDataset.from_processed(
        split="train", variant=conf["data_variant"],
        manifest_name=conf["manifest_file"], max_duration_seconds=max_dur
    )
    val_ds = SundaASRDataset.from_processed(
        split="val", variant=conf["data_variant"],
        manifest_name=conf["manifest_file"], max_duration_seconds=max_dur
    )
    
    bundle = load_base_model(conf, for_training=True)
    bundle = attach_lora(bundle, conf.get("lora", {}))
    collator = Qwen2AudioTrainingCollator(bundle.processor, instruction=instruction)
    
    train_conf = dict(conf.get("training"), {})
    train_conf["output_dir"] = str(run_dir)
    train_conf["seed"] = conf["seed"]
    train_conf["instruction"] = instruction
    
    resume_checkpoint = _find_latest_checkpoint(run_dir)
    if resume_checkpoint:
        print(f"[run] melanjutkan dari checkpoint: {resume_checkpoint}")
    
    result = train_lora(
        bundle=bundle, train_dataset=train_ds, val_dataset=val_ds,
        collator=collator, config=train_conf, resume_from_checkpoint=resume_checkpoint,
    )
    
    del bundle, collator, train_ds, val_ds
    _clear_cuda
    return result.adapter_dir

def _run_prediction(conf: dict[str, Any], run_dir: Path, adapter_dir: Path | None, dry_run: bool) -> None:
    """Menjalankan inferensi satu split + satu konfigurasi decoding -> CSV (utt_id, ref, hyp)"""
    
    pred_dir = ensure_dir(run_dir/ "predictions")
    decodings: list[dict[str, Any]] = conf["decoding"]
    splits: list[str] = conf["splits_to_predict"]
        
    if dry_run:
        manifest_df = read_csv(DATA_PROCESSED / conf["manifest_file"])
        splits_df = read_csv(DATA_PROCESSED / "splits.csv")
        merged = manifest_df.merge(splits_df, on="utt_id", how="inner")
        
        for split in splits:
            split_df = merged[merged["split"] == split].reset_index(drop=True)
            for dec_conf in decodings:
                fname = _prediction_filename(split, dec_conf, len(decodings))
                out_csv = pred_dir / fname
                if out_csv.exists() and len(read_csv(out_csv)) >= len(split_df):
                    print(f"[run][dry-run] Prediksi: '{fname}' lengkap. Lewati ke step berikutnya.")
                    continue
                
                pred_df = pd.DataFrame({
                    "utt_id": split_df["utt_id"],
                    "ref": split_df["text"],
                    "hyp": split_df["text"],
                })
                print(
                    f"[run][dry-run] Simulasi prediksi split='{split}"
                    f"decoding='{dec_conf['name']}' ({len(pred_df)} baris) -> {fname}"
                )
                write_csv(pred_df, out_csv)
            return 
        
    from sunda_asr.modeling.dataset import SundaASRDataset
    from sunda_asr.modeling.inference import estimate_max_new_tokens, predict_split
    from sunda_asr.modeling.loader import load_adapter, load_base_model
    from sunda_asr.modeling.prompt import TRANSCRIPTION_INSTRUCTION    

    instruction = conf.get("instruction") or TRANSCRIPTION_INSTRUCTION
    eval_batch_size = int(conf.get("eval_batch_size", 4))
    max_duration = conf.get("max_duration_seconds", 30.0)
    
    datasets = {
        split: SundaASRDataset.from_processed(
            split=split,
            variant=conf["data_variant"],
            manifest_name= conf["manifest_file"],
            max_duration_seconds=max_duration
        )
        for split in splits
    }
    
    pending: list[tuple[str, dict[str, Any], Path]] = []
    for split in splits:
        for dec_conf in decodings:
            fname = _prediction_filename(split, dec_conf, len(decodings))
            out_csv = pred_dir / fname
            if out_csv.exists() and len(read_csv(out_csv)) >= len(datasets[split]):
                print(f"[run] Prediksi '{fname}' melewati ({len(datasets[split])}) baris.")
            else:
                pending.append((split, dec_conf, out_csv))
    
    if not pending:
        return 
    
    bundle = load_base_model(conf, for_training=False)
    if adapter_dir is not None:
        bundle = load_adapter(bundle, adapter_dir, adapter_name="best")
        
    auto_max_tokens: int | None = None
    if any(d.get("max_new_tokens") in (None, "auto") for _, d, _ in pending):
        ref_ds = datasets.get("val") or next(iter(datasets.value()))
        auto_max_tokens = estimate_max_new_tokens(ref_ds, bundle.processor.tokenizer)
        print(f"[run] Estimasi max_new_tokens otomatis: {auto_max_tokens}")
        
    for split, dec_conf, out_csv in pending:
        gen_conf = dict(dec_conf)
        if gen_conf.get("max_new_tokens") in (None, "auto"):
            gen_conf["max_new_tokens"] = auto_max_tokens
        print(f"[run] Prediksi spliy='{split}' decoding='{dec_conf['name']} -> {out_csv.name}")
        
        predict_split(
            bundle=bundle,
            dataset=datasets[split],
            output_path=out_csv,
            generation_config=gen_conf,
            batch_size=eval_batch_size,
            instruction=instruction
        )
    
    del bundle
    _clear_cuda()
    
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
    
    _run_prediction(conf, run_dir, adapter_dir=adapter_dir, dry_run=dry_run)
    
    duration = time.perf_counter() - t0
    run_info = _collect_run_info(conf, start_time, duration, dry_run=dry_run)
    write_json(run_info, run_dir / "run_info.json")
    touch_file(done_marker)
    print(f"[run] '{run_id}' selesai dalam {duration:.2f}s _> {run_dir}")
    
    if make_zip:
        zip_path = OUTPUT_RUNS / f"{run_id}.zip"
        save_zip(run_dir, zip_path)
        print(f"[run] disimpan di :{zip_path}")
    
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