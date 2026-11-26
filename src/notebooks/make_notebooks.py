"""Make Notebooks: configs/runs.yaml -> notebooks/run/<akun>/<run_id>.ipynb"""

import argparse
import json
import sys 
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
        
from sunda_asr.common.paths import ensure_dir
from sunda_asr.experiment.runs import load_runs

RUN_NOTEBOOKS_DIR: Path = Path(__file__).resolve().parent / "run"

GITHUB_REPO: str = "nazihnajmudin/IF4071-ASR-Bahasa-Sunda"
GITHUB_BRANCH: str = "feat/experiments"

def _md_cell(lines: list[str]) -> dict[str, Any]:
    """Memanggil setiap sel markdown"""
    return {"cell_type": "markdown", "metadata": {}, "source": [f"{line}\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),}

def _code_cell(lines: list[str]) -> dict[str, Any]:
    """Memanggil setiap sel kode Python"""
    return {"cell_type": "code", "execution_count": None,  "metadata": {}, "outputs": [] , "source": [f"{line}\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),}

def _build_notebook(run_conf: dict[str, Any], repo: str, branch: str) -> dict[str, Any]:
    """Menyusun struktur JSON untuk notebook (.ipynb) untuk satu tun di Kaggle."""
    run_id = run_conf["run_id"]
    account = run_conf["account"]
    desc = run_conf.get("description", "-")
    
    cells = [
        _md_cell([
            f"# Run `{run_id}` ({account})",
            "",
            f"- **Deskripsi:** {desc}",
            f"- **Tipe:** `{run_conf['type']}` | **Model:** `{run_conf['model_id']}`",
            f"- **Varian data:** `{run_conf['data_variant']}` (`{run_conf['manifest_file']}`)",
            "",
            "**Checklist sebelum Save Version (GPU T4):**",
            "1. Aktifkan **Accelerator: GPU T4 x2 / T4** dan **Internet: On**.",
            "2. Aktifkan Kaggle Secret **`GITHUB_TOKEN`** (dan **`HF_TOKEN`** jika model memerlukan login Hugging Face).",
            "3. Attach Kaggle Dataset **`data/processed/`** (dan output versi sebelumnya jika ingin *resume*).",
        ]),
        _code_cell([
            f'RUN_ID = "{run_id}"',
            f'GITHUB_REPO = "{repo}"',
            f'GITHUB_BRANCH = "{branch}"',
            "DRY_RUN = False  # Ubah ke True jika hanya ingin tes alur Kaggle sebelum modeling selesai",
        ]),
        _md_cell(["## 1. Setup Repo, Secrets, dan Library"]),
        _code_cell([
            "import os",
            "import subprocess",
            "import sys",
            "from pathlib import Path",
            "",
            "from kaggle_secrets import UserSecretsClient",
            "",
            "secrets = UserSecretsClient()",
            'github_token = secrets.get_secret("GITHUB_TOKEN")',
            "",
            "# Opsional: HF_TOKEN untuk akses/download lebih cepat dari Hugging Face",
            "try:",
            '    os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")',
            "except Exception:",
            '    print("[setup] HF_TOKEN tidak diset, lanjut tanpa token HF.")',
            "",
            'repo_dir = Path("/kaggle/working/repo")',
            "if not repo_dir.exists():",
            '    clone_url = f"https://{github_token}@github.com/{GITHUB_REPO}.git"',
            '    subprocess.run(["git", "clone", "-b", GITHUB_BRANCH, clone_url, str(repo_dir)], check=True)',
            "else:",
            '    subprocess.run(["git", "-C", str(repo_dir), "pull", "origin", GITHUB_BRANCH], check=True)',
            "",
            'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)',
            'subprocess.run(["uv", "pip", "install", "--python", sys.executable, "-q", "--no-deps", "-U", "bitsandbytes>=0.46.1"], check=True)',
            "",
            'src_path = str(repo_dir / "src")',
            "if src_path not in sys.path:",
            "    sys.path.insert(0, src_path)",
            "",
            'print(f"[setup] Repo siap di {repo_dir}")',
        ]),
        _md_cell(["## 2. Verifikasi GPU & Dataset"]),
        _code_cell([
            "import torch",
            "from sunda_asr.common.paths import DATA_PROCESSED",
            "",
            'print("CUDA available:", torch.cuda.is_available())',
            "if torch.cuda.is_available():",
            '    print("GPU:", torch.cuda.get_device_name(0))',
            "elif not DRY_RUN:",
            '    raise RuntimeError("GPU belum aktif! Aktifkan Accelerator: GPU T4 di panel kanan Kaggle.")',
            "",
            'print("DATA_PROCESSED:", DATA_PROCESSED)',
            'audio_dir = DATA_PROCESSED / "audio"',
            "if not audio_dir.exists():",
            '    raise FileNotFoundError(',
            '        f"Folder audio tidak ditemukan di {DATA_PROCESSED}. "',
            '        "Pastikan Kaggle Dataset data/processed sudah di-Add Input dan paths.py mengecek /kaggle/input lebih dulu."',
            "    )",
            'variants = [p.name for p in audio_dir.iterdir() if p.is_dir()]',
            'print("Varian audio tersedia:", variants)',
        ]),
        _md_cell(["## 3. Jalankan Eksperimen End-to-End (Resume -> Train -> Predict -> Zip)"]),
        _code_cell([
            "from sunda_asr.experiment.run import run_experiment",
            "",
            "run_dir = run_experiment(run_id=RUN_ID, dry_run=DRY_RUN, make_zip=True)",
            'print(f"[done] Output tersimpan di: {run_dir}")',
        ]),
        _md_cell([
            "## 4. Verifikasi File Output",
            "Unduh file `/kaggle/working/output/runs/<run_id>.zip` ke folder `output/inbox/` di repo lokal.",
        ]),
        _code_cell([
            "from sunda_asr.common.paths import OUTPUT_RUNS",
            "",
            'zip_path = OUTPUT_RUNS / f"{RUN_ID}.zip"',
            'print("Zip ada:", zip_path.exists(), "| Ukuran (MB):", round(zip_path.stat().st_size / 1e6, 2) if zip_path.exists() else 0)',
            "for p in sorted(run_dir.rglob('*')):",
            "    if p.is_file():",
            '        print(" -", p.relative_to(run_dir))',
        ]),
        _code_cell([
            "%cd /kaggle/working",
            "from IPython.display import FileLink, display",
            "",
            'display(FileLink(f"output/runs/{RUN_ID}.zip"))',
        ]),
    ]
    
    return{
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "Python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.10",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    
def generate_notebooks(repo: str= GITHUB_REPO, branch: str = GITHUB_BRANCH, force: bool = False) -> None:
    """Membaca configs/runs.yaml dan mengenerasi notebook di src/notebooks/run/<akun>/<run_id>.ipynb."""
    runs = load_runs()
    created = 0
    skipped = 0
    
    for conf in runs:
        account_dir = ensure_dir(RUN_NOTEBOOKS_DIR / conf["account"])
        nb_path = account_dir / f"{conf['run_id']}.ipynb"
        
        if nb_path.exists() and not force:
            print(f"[skip] notebook sudah ada: {nb_path.relative_to(RUN_NOTEBOOKS_DIR.parent.parent)}")
            skipped += 1
            continue
        
        nb_json = _build_notebook(conf, repo=repo, branch=branch)
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=2, ensure_ascii=False)
            print(f"[ok] Menghasilkan: {nb_path.relative_to(RUN_NOTEBOOKS_DIR.parent.parent)}")
            created += 1
            
    print(f"Hasil: {created}, Lewat: {skipped}.")
    
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate notebook run dari configs/runs.yaml")
    parser.add_argument("--repo", default=GITHUB_REPO, help="Format owner/repo")
    parser.add_argument("--branch", default=GITHUB_BRANCH, help="Branch Github di clone")
    parser.add_argument("--force", action="store_true", help="Menimpa notebook yang sudah ada")
    args = parser.parse_args()
    generate_notebooks(repo=args.repo, branch=args.branch, force=args.force)
    
if __name__ == "__main__":
    main()