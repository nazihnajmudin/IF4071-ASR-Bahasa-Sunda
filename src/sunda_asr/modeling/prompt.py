from __future__ import annotations

from sunda_asr.prepare.cleaning import normalize_text

# Qwen2-Audio-Instruct udah ada system prompt di chat template-nya.
TRANSCRIPTION_INSTRUCTION = (
    "Transcribe this audio in Sundanese. Return only the lowercase "
    "transcription without punctuation."
)

def user_content(instruction: str = TRANSCRIPTION_INSTRUCTION) -> list[dict[str, str]]:
    # Konten user satu-turn, URL cuma placeholder
    return [
        {"type": "audio", "audio_url": "<local-audio>"},
        {"type": "text", "text": instruction},
    ]

def build_prefix_messages(instruction: str = TRANSCRIPTION_INSTRUCTION) -> list[dict]:
    return [{"role": "user", "content": user_content(instruction)}]

def build_training_messages(text: str, instruction: str = TRANSCRIPTION_INSTRUCTION) -> list[dict]:
    return [
        {"role": "user", "content": user_content(instruction)},
        {"role": "assistant", "content": normalize_text(text)},
    ]

def normalize_hypothesis(text: str) -> str:
    return normalize_text(text)
