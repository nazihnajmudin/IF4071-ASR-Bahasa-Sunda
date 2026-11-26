from __future__ import annotations

import inspect
import json
from importlib.metadata import version
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from sunda_asr.modeling.loader import adapter_diagnostics

@dataclass
class TrainingResult:
    adapter_dir: Path
    history_path: Path

def train_lora(bundle: Any, train_dataset: Any, val_dataset: Any, collator: Any, config: dict[str, Any], resume_from_checkpoint: str | None = None) -> TrainingResult:
    # Fine-tune, simpan best adapter
    from transformers import Trainer, TrainingArguments

    output_dir = Path(config["output_dir"]); output_dir.mkdir(parents=True, exist_ok=True)
    if bundle.lora_config is None:
        raise ValueError("attach_lora() harus dipanggil sebelum train_lora()")
    diagnostics = adapter_diagnostics(bundle.model, bundle.lora_config["scope"])
    eval_data = val_dataset
    limit = config.get("eval_max_samples")
    if limit is not None and len(val_dataset) > int(limit):
        import random
        indices = random.Random(int(config.get("seed", 42))).sample(range(len(val_dataset)), int(limit))
        eval_data = [val_dataset[index] for index in indices]
    kwargs = dict(output_dir=str(output_dir / "checkpoints"), learning_rate=float(config.get("learning_rate", 2e-4)),
                  num_train_epochs=float(config.get("num_train_epochs", 3)), per_device_train_batch_size=int(config.get("per_device_train_batch_size", 1)),
                  per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 1)), gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 16)),
                  fp16=True, gradient_checkpointing=True, remove_unused_columns=False, logging_steps=int(config.get("logging_steps", 10)), max_grad_norm=float(config.get("max_grad_norm", 0.3)),
                  save_steps=int(config.get("save_steps", 50)), eval_steps=int(config.get("eval_steps", 50)),
                  save_total_limit=int(config.get("save_total_limit", 2)), load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                  dataloader_num_workers=int(config.get("dataloader_num_workers", 2)), report_to="none",
                  seed=int(config.get("seed", 42)), warmup_steps=float(config.get("warmup_steps", 30)))
    supported = inspect.signature(TrainingArguments).parameters
    kwargs["eval_strategy" if "eval_strategy" in supported else "evaluation_strategy"] = "steps"
    args = TrainingArguments(**kwargs)
    trainer = Trainer(model=bundle.model, args=args, train_dataset=train_dataset, eval_dataset=eval_data,
                      data_collator=collator)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    best = output_dir / "best"; trainer.save_model(str(best)); bundle.processor.save_pretrained(str(best))
    history = pd.DataFrame(trainer.state.log_history); history_path = output_dir / "history.csv"; history.to_csv(history_path, index=False)
    try:
        versions = {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")}
    except Exception as error:
        versions = {"unavailable": str(error)}
    metadata = {"diagnostics": diagnostics, "best_checkpoint": trainer.state.best_model_checkpoint,
                "model_id": bundle.model_id, "revision": bundle.revision,
                "instruction": config.get("instruction"), "training_config": config,
                "lora_config": bundle.lora_config, "versions": versions}
    (output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return TrainingResult(best, history_path)
