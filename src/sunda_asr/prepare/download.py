"""Download: GitHub korpus -> data/raw/<korpus>"""

import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

from sunda_asr.common.io import remove_dir
from sunda_asr.common.paths import DATA_RAW ,ensure_dir

DEFAULT_REPOS: dict[str, str] = {
    "kelompok": "https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda.git",
    "pair": "https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda.git"
}

def _build_auth_url(repo_url: str, token: str | None) -> str:
    """Membangun url repository secara dinamis jika ada token atau tidak."""
    if not token or not repo_url.startswith("https://"):
        return repo_url
    return repo_url.replace("https://", f"https://x-access-token:{token}@", 1)

def clone_repo(        
        repo_url: str,
        dest_dir: Path | str,
        token: str | None = None,
        force: bool = False
) -> Path:
    """Melakukan cloning repository."""
    target = Path(dest_dir)

    if target.exists() and any(target.iterdir()):
        if not force:
            print(f"[download] download diberhentikan: Repo sudah ada.")
            return target
        print(f"[download] download direktori ditemukan menghapus direktori: {target}")

    ensure_dir(target.parent)
    auth_url = _build_auth_url(repo_url, token)

    print(f"[download] Memulai pengunduhan/kloning repo {repo_url} -> {target} ...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", auth_url, str(target)],
            check=True
        )
    except subprocess.CalledProcessError as exc:
        remove_dir(target)
        raise RuntimeError(f"Gagal melakukan kloning {repo_url}") from exc

    return target

def run_download(
        repos: dict[str, str] | None = None,
        force: bool = False,
        token: str | None = None,
) -> dict[str, Path]:
    """Mengeksekusi kloning repository."""
    load_dotenv()
    resolved_token = token or os.getenv("GITHUB_TOKEN")
    repo_map = repos or DEFAULT_REPOS

    cloned_paths: dict[str, Path] = {}
    for corpus_name, repo_url in repo_map.items():
        dest = DATA_RAW / corpus_name
        cloned_paths[corpus_name] = clone_repo(
            repo_url=repo_url,
            dest_dir=dest,
            token=resolved_token,
            force=force
        )

    return cloned_paths

if __name__ == "__main__":
    run_download()