# Model: Qwen2-Audio-7B-Instruct, Adapter: QLoRA.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

DEFAULT_MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"
LORA_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


@dataclass
class ModelBundle:
    model: Any
    processor: Any
    model_id: str
    revision: str
    lora_config: dict[str, Any] | None = None


def _language_targets(model: Any) -> list[str]:
    targets = [name for name, _ in model.named_modules()
               if (name.startswith("language_model.") or ".language_model." in name)
               and name.rsplit(".", 1)[-1] in LORA_LEAVES]
    if not targets:
        raise RuntimeError("Modul language_model Qwen2-Audio untuk LoRA tidak ditemukan")
    return targets


def load_base_model(config: dict[str, Any], for_training: bool = False) -> ModelBundle:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

    model_id = config.get("model_id", DEFAULT_MODEL_ID)
    if model_id != DEFAULT_MODEL_ID:
        raise ValueError("Loader ini hanya mendukung Qwen/Qwen2-Audio-7B-Instruct")
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "torch_dtype": torch.float16}
    if config.get("load_in_4bit", True):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    revision = config.get("revision", "main")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, revision=revision, **kwargs)
    if for_training:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return ModelBundle(model=model, processor=processor, model_id=model_id, revision=revision)

def attach_lora(bundle: ModelBundle, config: dict[str, Any]) -> ModelBundle:
    # LoRA hanya pada projection MLP/attention language model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(bundle.model, use_gradient_checkpointing=True)
    scope = config.get("scope", "llm")
    if scope not in {"llm", "llm+audio"}:
        raise ValueError("lora.scope harus 'llm' atau 'llm+audio'")
    targets = _language_targets(model)
    if scope == "llm+audio":
        targets += [name for name, _ in model.named_modules() if "audio" in name.lower() and name.rsplit(".", 1)[-1] in LORA_LEAVES]
    lora = LoraConfig(r=int(config.get("r", 16)), lora_alpha=int(config.get("lora_alpha", 32)),
                      lora_dropout=float(config.get("lora_dropout", 0.05)), bias="none",
                      task_type="CAUSAL_LM", target_modules=targets)
    bundle.model = get_peft_model(model, lora)
    bundle.lora_config = {"r": int(config.get("r", 16)), "lora_alpha": int(config.get("lora_alpha", 32)), "lora_dropout": float(config.get("lora_dropout", 0.05)), "scope": scope}
    for name, param in bundle.model.named_parameters():
        if "lora_" in name:
            param.data = param.data.float()
    return bundle

def load_adapter(bundle: ModelBundle, adapter_path: str | Path, adapter_name: str = "best") -> ModelBundle:
    from peft import PeftModel
    if isinstance(bundle.model, PeftModel):
        if adapter_name in bundle.model.peft_config:
            raise ValueError(f"Adapter {adapter_name!r} sudah terpasang; pilih nama lain.")
        bundle.model.load_adapter(str(adapter_path), adapter_name=adapter_name)
        bundle.model.set_adapter(adapter_name)
    else:
        bundle.model = PeftModel.from_pretrained(bundle.model, str(adapter_path), adapter_name=adapter_name)
    return bundle


def disable_adapter(model: Any):
    # Context manager zero shot base model, caller pake with
    return model.disable_adapter()

def adapter_diagnostics(model: Any, scope: str = "llm") -> dict[str, int]:
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise AssertionError("Parameter trainable harus hanya adapter LoRA")
    if scope == "llm" and any("audio" in name.lower() for name, _ in trainable):
        raise AssertionError("Audio tower tidak boleh mendapat LoRA pada run utama")
    if any(param.dtype != torch.float32 for _, param in trainable):
        raise AssertionError("Parameter LoRA harus float32 untuk fp16 training")
    return {"trainable_parameters": sum(p.numel() for _, p in trainable), "adapter_tensors": len(trainable)}
