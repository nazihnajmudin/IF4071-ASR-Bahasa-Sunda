"""Runs: configs/runs.yaml -> daftar run"""

from copy import deepcopy
from pathlib import Path
from typing import Any

from sunda_asr.common.io import read_yaml
from sunda_asr.common.paths import CONFIGS_DIR

RUNS_CONFIG_PATH: Path = CONFIGS_DIR / "runs.yaml"

REQUIRED_FIELDS: tuple[str, ...] = (
    "run_id", "account", "model_id", "type", "data_variant",
    "manifest_file", "prompt_id", "seed", "splits_to_predict", "decoding",
)

VALID_RUN_TYPES: set[str] = {"zero-shot", "qlora"}

def _merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Menggabungkan konfigurasi default dengan override dalam satu run."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged

def _validate_run(conf: dict[str, Any]) -> None:
    """Memastikan field wajib dan nilai penting pada satu config"""
    missing = [k for k in REQUIRED_FIELDS if k not in conf or conf[k] is None]
    
    if missing:
        raise ValueError(
            f"Config run '{conf.get('run_id', '<unknown>')}' Kekurangan Field: {missing}"
        )
        
    if conf["type"] not in VALID_RUN_TYPES:
        raise ValueError(
            f"Run '{conf['run_id']}': type '{conf['type']} tidak valid."
            f"Pilihan: {sorted(VALID_RUN_TYPES)}"
        )
    
    if not isinstance(conf["decoding"], list) or len(conf["decoding"]) == 0:
        raise ValueError(
            f"Run '{conf['run_id']}' : field 'decoding' harus list tidak kosong"
        )
    
    for dec in conf["decoding"]:
        if not isinstance(dec, dict) or "name" not in dec:
            raise ValueError(
                f"Run '{conf['run_id']}': setiap item di 'decoding' harus dict dengan key 'name'."
            )
    
def load_runs(config_path: Path | str = RUNS_CONFIG_PATH) -> list[dict[str, Any]]:
    """Membaca seluruh daftar run yang digabung dan divalidasi"""
    
    raw = read_yaml(config_path)
    defaults: dict[str, Any] = raw.get("defaults", {})
    raw_runs: list[dict[str, Any]] = raw.get("runs", [])
    
    if not raw_runs:
        raise ValueError(
            f"Tidak ada daftar 'runs' pada {config_path}" 
        )
    
    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    
    for entry in raw_runs:
        conf = _merge_config(defaults, entry)
        _validate_run(conf)
        
        run_id = conf["run_id"]
        if run_id in seen_ids:
            raise ValueError(
                f"Duplikat run_id ditemukan: '{run_id}'"
            )
        seen_ids.add(run_id)
        runs.append(conf)
    
    return runs

def get_run(run_id: str, config_path: Path | str = RUNS_CONFIG_PATH) -> dict[str, Any]:
    """Mengambil konfigurasi satu run dari run_id"""
    for conf in load_runs(config_path):
        if conf["run_id"] == run_id:
            return conf
    raise KeyError(f"run_id '{run_id}' tidak ditemukan di {config_path}")

def get_runs_by_account(account: str, config_path: Path | str = RUNS_CONFIG_PATH) -> list[dict[str, Any]]:
    """Mengambil daftar run ke satu akun Kaggle tertentu"""
    return [conf for conf in load_runs(config_path) if conf["account"] == account]
        
        
if __name__ == "__main__":
    all_runs = load_runs()
    print(f"Berhasil memuat {len(all_runs)} run dari {RUNS_CONFIG_PATH}:")
    for run in all_runs:
        print(
            f"  - {run['run_id']:22s} | {run['account']:6s} | "
            f"{run['type']:9s} | variant={run['data_variant']} | "
            f"decoding={[decode['name'] for decode in run['decoding']]}"
        )