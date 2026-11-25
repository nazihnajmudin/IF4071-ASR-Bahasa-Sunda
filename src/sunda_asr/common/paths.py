"""Paths: root repo, data, output, deteksi Kaggle"""

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
IS_KAGGLE: bool = Path("/kaggle/working").exists()

def _resolve_processed_dir() -> Path:
    """Mengembalikan path direktori **processed** secara dinamis serta digunakan untuk mencari manifest.csv dan splits.csv pada lingkungan **Kaggle**."""
    if not IS_KAGGLE:
        return REPO_ROOT / "data" / "processed"

    for base_dir in (Path("/kaggle/working"), Path("/kaggle/input")):
        if base_dir.exists():
            for manifest_path in base_dir.rglob("manifest.csv"):
                parent = manifest_path.parent
                if (parent / "splits.csv").exists():
                    return parent

    raise FileNotFoundError(
        "Dataset processed (manifest.csv + splits.csv + audio) di repository tidak ditemukan."
        "Pastikan dataset (manifest.csv + splits.csv + audio) sudah tersedia di repository atau pada kaggle/input!"
    )

CONFIGS_DIR: Path = REPO_ROOT / "configs"
DATA_RAW: Path = REPO_ROOT / "data" / "raw"
DATA_FORMATTED: Path = REPO_ROOT / "data" / "formatted"
DATA_PROCESSED: Path = _resolve_processed_dir()

OUTPUT_EDA: Path = REPO_ROOT / "output" / "eda"
OUTPUT_INBOX: Path = REPO_ROOT / "output" / "inbox"
OUTPUT_EVAL: Path = REPO_ROOT / "output" / "eval"
OUTPUT_RUNS: Path = (
    Path("/kaggle/working/output/runs") if IS_KAGGLE else REPO_ROOT / "output" / "runs"
)

def ensure_dir(path: Path) -> Path:
    """Digunakan untuk menyimpan hasil keluaran ke direktori berdasarkan path yang telah ditentukan."""
    path.mkdir(parents=True, exist_ok=True)
    return path

def get_run_dir(run_id: str) -> Path:
    """Mengembalikan direktori untuk hasil eksperimen **run_{id}**."""
    return ensure_dir(OUTPUT_RUNS / run_id)

def resolve_audio_path(rel_path: str, variant: str = 'base') -> Path:
    """Mengembalikan path audio berdasarkan hasil pembacaan kolom **audio_path** pada **manifest.csv**."""
    return DATA_PROCESSED / "audio" / variant / rel_path