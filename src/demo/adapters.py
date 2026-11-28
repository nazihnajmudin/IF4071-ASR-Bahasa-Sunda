"""Adapters: zip run (lokal atau Drive) -> <runs_dir>/<run_id>/{config.json, best/, predictions/}"""

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sunda_asr.common.paths import OUTPUT_RUNS

KEEP = ("config.json", "best/", "predictions/")


def extract_run(zip_path: Path | str, runs_dir: Path | str = OUTPUT_RUNS) -> Path:
    """zip run -> <runs_dir>/<run_id>/, tanpa checkpoints"""
    zip_path = Path(zip_path)
    run_id = zip_path.stem
    dest = Path(runs_dir).resolve() / run_id
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        configs = sorted((n for n in names if n.endswith("config.json") and "/best/" not in f"/{n}"), key=len)
        if not configs:
            raise ValueError(f"config.json tidak ada di {zip_path.name}")
        prefix = configs[0][: -len("config.json")]  # zip dari tim tanpa folder induk, prefix biasanya kosong
        count = 0
        for name in names:
            rel = name[len(prefix):] if name.startswith(prefix) else None
            if rel is None or not rel.startswith(KEEP):
                continue
            target = (dest / rel).resolve()
            if dest not in target.parents:
                raise ValueError(f"Path tidak aman di zip: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    print(f"[adapters] {run_id}: {count} file -> {dest}")
    return dest


def download_drive(folder_url: str, runs_dir: Path | str = OUTPUT_RUNS, run_ids: list[str] | None = None) -> list[Path]:
    """folder Drive berisi <run_id>.zip -> unduh satu per satu, ekstrak, hapus zip"""
    import gdown

    files = gdown.download_folder(folder_url, skip_download=True, quiet=True)
    done = []
    with tempfile.TemporaryDirectory() as tmp:
        for item in files:
            name = Path(item.path).name
            if not name.endswith(".zip") or (run_ids and Path(name).stem not in run_ids):
                continue
            if (Path(runs_dir) / Path(name).stem / "config.json").exists():
                print(f"[adapters] {name} sudah ada, dilewati")
                continue
            zip_path = Path(tmp) / name
            gdown.download(id=item.id, output=str(zip_path), quiet=False)
            done.append(extract_run(zip_path, runs_dir))
            zip_path.unlink()
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Siapkan adapter run untuk demo")
    parser.add_argument("--zips", nargs="*", default=[], help="zip run lokal")
    parser.add_argument("--drive_folder", default=None, help="URL folder Drive berisi zip run")
    parser.add_argument("--runs_dir", default=str(OUTPUT_RUNS))
    args = parser.parse_args()
    for zip_path in args.zips:
        extract_run(zip_path, args.runs_dir)
    if args.drive_folder:
        download_drive(args.drive_folder, args.runs_dir)


if __name__ == "__main__":
    main()
