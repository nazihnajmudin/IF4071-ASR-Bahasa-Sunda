"""Engine demo: base Qwen2-Audio + adapter per run -> transkripsi"""

import random
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from sunda_asr.common.io import TARGET_SR, read_audio, read_csv, read_json, read_yaml
from sunda_asr.common.paths import CONFIGS_DIR, DATA_PROCESSED, OUTPUT_RUNS, resolve_audio_path
from sunda_asr.modeling.prompt import TRANSCRIPTION_INSTRUCTION, normalize_hypothesis

MAX_SECONDS = 30.0
DECODINGS = {"greedy": 1, "beam3": 3}


# Run Registry

@dataclass
class RunEntry:
    run_id: str
    description: str
    run_type: str
    variant: str
    manifest_file: str
    instruction: str
    model_conf: dict
    run_dir: Path
    adapter_dir: Path | None

    @property
    def ready(self) -> bool:
        return self.run_type == "zero-shot" or self.adapter_dir is not None

    @property
    def label(self) -> str:
        status = "" if self.ready else " (adapter belum ada)"
        return f"{self.run_id}: {self.description}{status}"


def find_runs(runs_dir: Path | str = OUTPUT_RUNS) -> dict[str, RunEntry]:
    """<runs_dir>/<run_id>/config.json -> {run_id: RunEntry}"""
    runs = {}
    for config_path in sorted(Path(runs_dir).glob("*/config.json")):
        conf = read_json(config_path)
        best = config_path.parent / "best"
        runs[conf["run_id"]] = RunEntry(
            run_id=conf["run_id"],
            description=conf.get("description", ""),
            run_type=conf["type"],
            variant=conf.get("data_variant", "base"),
            manifest_file=conf.get("manifest_file", "manifest.csv"),
            instruction=conf.get("instruction") or TRANSCRIPTION_INSTRUCTION,
            model_conf={k: conf[k] for k in ("model_id", "revision", "load_in_4bit") if k in conf},
            run_dir=config_path.parent,
            adapter_dir=best if (best / "adapter_model.safetensors").exists() else None,
        )
    return runs


def saved_predictions(run: RunEntry, split: str = "test", decoding: str = "greedy") -> pd.DataFrame | None:
    """predictions/<split>.csv atau <split>_<decoding>.csv -> DataFrame"""
    for name in (f"{split}_{decoding}.csv", f"{split}.csv"):
        path = run.run_dir / "predictions" / name
        if path.exists():
            return read_csv(path)
    return None


# Audio Preprocessing

def _variant_dbfs() -> float:
    conf = read_yaml(CONFIGS_DIR / "prepare.yaml")
    return float(conf.get("variant", {}).get("target_dbfs", -20))


def _min_rms() -> float:
    conf = read_yaml(CONFIGS_DIR / "prepare.yaml")
    return float(conf.get("cleaning", {}).get("min_rms", 3e-3))


def prepare_audio(audio_path: str | Path, variant: str = "base") -> tuple[np.ndarray, list[str]]:
    """file audio -> waveform 16 kHz mono sesuai varian, catatan"""
    wave, sr = read_audio(audio_path)
    notes = []
    if len(wave) == 0:
        raise ValueError("Audio kosong")
    if float(np.sqrt(np.mean(wave ** 2))) < _min_rms():
        notes.append("audio sangat pelan atau hening")
    if variant == "vad_rms":
        # silero VAD dimuat saat import, hanya untuk run vad_rms
        from sunda_asr.prepare.variants import normalize_rms, vad
        wave = normalize_rms(vad(wave, sr), _variant_dbfs())
    elif variant != "base":
        raise ValueError(f"Varian audio {variant!r} belum didukung demo")
    if len(wave) > MAX_SECONDS * sr:
        wave = wave[: int(MAX_SECONDS * sr)]
        notes.append(f"audio dipotong ke {MAX_SECONDS:.0f} detik")
    return wave.astype(np.float32), notes


def test_examples(n: int = 8, seed: int = 42) -> pd.DataFrame:
    """split test -> n contoh acak (utt_id, speaker, text, audio)"""
    data = read_csv(DATA_PROCESSED / "manifest.csv").merge(read_csv(DATA_PROCESSED / "splits.csv"), on="utt_id")
    test = data[data["split"] == "test"]
    test = test[test["duration"].astype(float) <= MAX_SECONDS]
    picked = test.sample(n=min(n, len(test)), random_state=seed).sort_values("utt_id")
    picked = picked.assign(audio=picked["audio_path"].map(lambda rel: str(resolve_audio_path(rel, "base"))))
    return picked[["utt_id", "speaker", "text", "audio"]].reset_index(drop=True)


# Model Engine

class DemoEngine:
    def __init__(self, runs_dir: Path | str = OUTPUT_RUNS, dry_run: bool = False) -> None:
        self.runs = find_runs(runs_dir)
        self.dry_run = dry_run
        self.bundle = None
        self.loaded: list[str] = []
        self.token_limits: dict[str, int] = {}
        self.lock = threading.Lock()

    def load_base(self) -> None:
        if self.dry_run or self.bundle is not None:
            return
        from sunda_asr.modeling.loader import load_base_model
        conf = next((r.model_conf for r in self.runs.values() if r.model_conf), {})
        self.bundle = load_base_model(conf, for_training=False)
        self.bundle.model.eval()

    def _max_new_tokens(self, run: RunEntry) -> int:
        # sama dengan max_new_tokens "auto" saat run: estimasi dari teks val
        if run.manifest_file not in self.token_limits:
            from sunda_asr.modeling.inference import estimate_max_new_tokens
            data = read_csv(DATA_PROCESSED / run.manifest_file).merge(read_csv(DATA_PROCESSED / "splits.csv"), on="utt_id")
            frame = data[data["split"] == "val"]
            limit = estimate_max_new_tokens(SimpleNamespace(frame=frame), self.bundle.processor.tokenizer)
            self.token_limits[run.manifest_file] = limit
        return self.token_limits[run.manifest_file]

    def _activate(self, run: RunEntry) -> Any:
        """run -> context generate dengan adapter run aktif"""
        if run.run_type == "zero-shot":
            return self.bundle.model.disable_adapter() if self.loaded else nullcontext()
        if run.adapter_dir is None:
            raise FileNotFoundError(f"Adapter {run.run_id} belum ada di {run.run_dir / 'best'}")
        if run.run_id not in self.loaded:
            from sunda_asr.modeling.loader import load_adapter
            load_adapter(self.bundle, run.adapter_dir, adapter_name=run.run_id)
            self.bundle.model.eval()
            self.loaded.append(run.run_id)
        self.bundle.model.set_adapter(run.run_id)
        return nullcontext()

    def _generate(self, wave: np.ndarray, run: RunEntry, num_beams: int) -> str:
        import torch
        from sunda_asr.modeling.collator import Qwen2AudioInferenceCollator

        collator = Qwen2AudioInferenceCollator(self.bundle.processor, run.instruction)
        batch = collator([{"utt_id": "demo", "audio": wave, "text": ""}])
        batch.pop("utt_id")
        batch.pop("ref")
        model = self.bundle.model
        inputs = {}
        for key, value in batch.items():
            if not hasattr(value, "to"):
                inputs[key] = value
            elif value.is_floating_point():
                inputs[key] = value.to(model.device, dtype=model.dtype)
            else:
                inputs[key] = value.to(model.device)
        eos = self.bundle.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        # adapter dimuat di luar inference_mode, sama seperti run
        adapter_context = self._activate(run)
        max_new_tokens = self._max_new_tokens(run)
        with torch.inference_mode(), adapter_context:
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                       num_beams=num_beams, eos_token_id=eos,
                                       repetition_penalty=1.0, no_repeat_ngram_size=0)
        answer = generated[:, inputs["input_ids"].shape[1]:]
        text = self.bundle.processor.batch_decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return normalize_hypothesis(text)

    def transcribe(self, audio_path: str | Path, run_id: str, decoding: str = "greedy") -> dict[str, Any]:
        """audio + run_id -> {text, notes, seconds, audio_seconds, adapter_cached}"""
        run = self.runs[run_id]
        wave, notes = prepare_audio(audio_path, run.variant)
        start = time.perf_counter()
        cached = run.run_type == "zero-shot" or run.run_id in self.loaded
        if self.dry_run:
            text = f"[dry run] {run_id} {decoding} {len(wave) / TARGET_SR:.1f} s"
        else:
            with self.lock:
                self.load_base()
                text = self._generate(wave, run, DECODINGS[decoding])
        return {"text": text, "notes": notes, "seconds": time.perf_counter() - start,
                "audio_seconds": len(wave) / TARGET_SR, "adapter_cached": cached}

    def vram_gb(self) -> float:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        return sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024 ** 3


# Parity Check

def check_parity(engine: DemoEngine, run_id: str, n: int = 20, seed: int = 42) -> pd.DataFrame:
    """transkripsi demo vs predictions/test tersimpan -> utt_id, saved, demo, same"""
    run = engine.runs[run_id]
    saved = saved_predictions(run, "test", "greedy")
    if saved is None:
        raise FileNotFoundError(f"Prediksi test {run_id} tidak ada")
    data = read_csv(DATA_PROCESSED / run.manifest_file).set_index("utt_id")
    ids = random.Random(seed).sample(sorted(saved["utt_id"].astype(str)), min(n, len(saved)))
    rows = []
    for utt_id in ids:
        # audio base + preprocessing demo, bukan file varian, agar jalur sama dengan input human
        audio = resolve_audio_path(data.loc[utt_id, "audio_path"], "base")
        demo = engine.transcribe(audio, run_id, "greedy")["text"]
        old = str(saved.loc[saved["utt_id"].astype(str) == utt_id, "hyp"].iloc[0])
        rows.append({"utt_id": utt_id, "saved": old, "demo": demo, "same": old == demo})
    return pd.DataFrame(rows)
