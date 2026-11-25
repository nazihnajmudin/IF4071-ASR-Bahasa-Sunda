from __future__ import annotations

from typing import Any

import torch

from sunda_asr.modeling.prompt import TRANSCRIPTION_INSTRUCTION, build_prefix_messages, build_training_messages


def _call_processor(processor: Any, texts: list[str], audios: list[Any]) -> Any:
    # compatibility adapter untuk perubahan ``audio``/``audios`` API
    kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
    try:
        return processor(audio=audios, **kwargs)
    except TypeError as first_error:
        try:
            return processor(audios=audios, **kwargs)
        except TypeError:
            raise RuntimeError("Processor Qwen2-Audio tidak menerima argumen audio maupun audios") from first_error


def _turn_end_token_id(tokenizer: Any) -> int:
    token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if token_id is None or token_id < 0 or token_id == tokenizer.unk_token_id:
        raise ValueError("Tokenizer tidak menyediakan token akhir turn <|im_end|>")
    return int(token_id)


def _chat_text(processor: Any, messages: list[dict], add_generation_prompt: bool) -> str:
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


class Qwen2AudioTrainingCollator:
    # Right-padding training batch dan masking prefix berdasarkan output processor
    def __init__(self, processor: Any, instruction: str = TRANSCRIPTION_INSTRUCTION) -> None:
        self.processor, self.instruction = processor, instruction
        self.processor.tokenizer.padding_side = "right"
        self.end_turn_id = _turn_end_token_id(self.processor.tokenizer)

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        self.processor.tokenizer.padding_side = "right"
        audios = [example["audio"] for example in examples]
        prefix_texts = [_chat_text(self.processor, build_prefix_messages(self.instruction), True) for _ in examples]
        full_texts = [_chat_text(self.processor, build_training_messages(e["text"], self.instruction), False) for e in examples]
        prefix = _call_processor(self.processor, prefix_texts, audios)
        batch = _call_processor(self.processor, full_texts, audios)
        labels = batch["input_ids"].clone()
        prefix_lengths = prefix["attention_mask"].sum(dim=1).tolist()
        full_lengths = batch["attention_mask"].sum(dim=1).tolist()
        for row, (prefix_length, full_length) in enumerate(zip(prefix_lengths, full_lengths, strict=True)):
            prefix_length, full_length = int(prefix_length), int(full_length)
            if prefix_length >= full_length:
                raise ValueError("Label kosong: full chat tidak lebih panjang daripada prefix")
            if not torch.equal(prefix["input_ids"][row, :prefix_length], batch["input_ids"][row, :prefix_length]):
                raise AssertionError("Prefix dan full input berbeda setelah pemrosesan audio")
            row_ids = batch["input_ids"][row, :full_length]
            ends = (row_ids == self.end_turn_id).nonzero(as_tuple=False).flatten()
            ends = ends[ends >= prefix_length]
            if len(ends) == 0:
                raise AssertionError("Token akhir turn tidak ditemukan dalam label")
            end = int(ends[-1])
            labels[row, :prefix_length] = -100
            labels[row, end + 1:] = -100
            if not torch.any(labels[row] != -100):
                raise AssertionError("Tidak ada token supervised setelah masking")
        batch["labels"] = labels
        return dict(batch)


class Qwen2AudioInferenceCollator:
    # Left-padding prefix-only batch untuk generate
    def __init__(self, processor: Any, instruction: str = TRANSCRIPTION_INSTRUCTION) -> None:
        self.processor, self.instruction = processor, instruction
        self.processor.tokenizer.padding_side = "left"

    def __call__(self, examples: list[dict]) -> dict[str, Any]:
        self.processor.tokenizer.padding_side = "left"
        texts = [_chat_text(self.processor, build_prefix_messages(self.instruction), True) for _ in examples]
        batch = dict(_call_processor(self.processor, texts, [e["audio"] for e in examples]))
        batch["utt_id"] = [str(e["utt_id"]) for e in examples]
        batch["ref"] = [str(e["text"]) for e in examples]
        return batch
