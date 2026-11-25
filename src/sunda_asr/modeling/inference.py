from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import pandas as pd
import torch

from sunda_asr.modeling.collator import Qwen2AudioInferenceCollator
from sunda_asr.modeling.prompt import TRANSCRIPTION_INSTRUCTION, normalize_hypothesis
from sunda_asr.prepare.cleaning import normalize_text


def estimate_max_new_tokens(dataset: Any, tokenizer: Any, multiplier: float = 1.3) -> int:
    lengths = [len(tokenizer.encode(normalize_text(str(text)), add_special_tokens=False)) + 1 for text in dataset.frame["text"]]
    return max(16, int(torch.tensor(lengths, dtype=torch.float).quantile(0.99).item() * multiplier + 0.999))

@torch.inference_mode()
def predict_split(bundle: Any, dataset: Any, output_path: str | Path, generation_config: dict[str, Any], batch_size: int = 4, instruction: str | None = None) -> pd.DataFrame:
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["utt_id", "ref", "hyp"])
    completed = set(existing.utt_id.astype(str))
    todo_indices = [i for i, utt_id in enumerate(dataset.frame["utt_id"]) if str(utt_id) not in completed]
    collator = Qwen2AudioInferenceCollator(bundle.processor, instruction or TRANSCRIPTION_INSTRUCTION)
    model = bundle.model; model.eval()
    eos = generation_config.get("eos_token_id", collator.processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    for start in range(0, len(todo_indices), batch_size):
        batch = collator([dataset[i] for i in todo_indices[start:start + batch_size]])
        meta = {key: batch.pop(key) for key in ("utt_id", "ref")}
        device_batch = {key: (value.to(model.device, dtype=model.dtype) if value.is_floating_point() else value.to(model.device)) if hasattr(value, "to") else value for key, value in batch.items()}
        generated = model.generate(**device_batch, max_new_tokens=int(generation_config["max_new_tokens"]),
                                  do_sample=bool(generation_config.get("do_sample", False)), num_beams=int(generation_config.get("num_beams", 1)), eos_token_id=eos,
                                  repetition_penalty=float(generation_config.get("repetition_penalty", 1.0)),
                                  no_repeat_ngram_size=int(generation_config.get("no_repeat_ngram_size", 0)))
        answer_ids = generated[:, device_batch["input_ids"].shape[1]:]
        hyps = collator.processor.batch_decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rows = pd.DataFrame({"utt_id": meta["utt_id"], "ref": meta["ref"], "hyp": [normalize_hypothesis(h) for h in hyps]})
        existing = pd.concat([existing, rows], ignore_index=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        existing.to_csv(temporary, index=False)
        os.replace(temporary, path)
    return existing
