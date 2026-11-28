"""Demo: audio -> transkripsi, pilih run"""

import argparse
import sys
from pathlib import Path

import gradio as gr
import jiwer
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.engine import DECODINGS, DemoEngine, saved_predictions, test_examples
from sunda_asr.common.paths import OUTPUT_RUNS
from sunda_asr.modeling.prompt import normalize_hypothesis

DEFAULT_RUN = "r02_qlora_base"


# Helpers

def _scores(ref: str, hyp: str) -> tuple[float | None, float | None]:
    ref = normalize_hypothesis(ref or "")
    if not ref:
        return None, None
    hyp = normalize_hypothesis(hyp or "")
    return round(jiwer.wer(ref, hyp) * 100, 2), round(jiwer.cer(ref, hyp) * 100, 2)


def _info(result: dict, run_id: str, decoding: str, ref: str) -> str:
    wer, cer = _scores(ref, result["text"])
    lines = [f"**Run:** `{run_id}` | **Decoding:** {decoding}",
             f"**Durasi audio:** {result['audio_seconds']:.1f} s | **Waktu:** {result['seconds']:.1f} s"
             + ("" if result["adapter_cached"] else " (termasuk muat adapter)")]
    if wer is not None:
        lines.append(f"**WER:** {wer}% | **CER:** {cer}%")
    for note in result["notes"]:
        lines.append(f"Catatan: {note}")
    return "\n\n".join(lines)


# UI

def build_app(engine: DemoEngine) -> gr.Blocks:
    """engine -> Gradio Blocks tiga tab"""
    # dry run: semua run bisa dipilih untuk uji UI
    ready = [r for r in engine.runs.values() if r.ready or engine.dry_run]
    run_choices = [(r.label, r.run_id) for r in ready]
    default_run = DEFAULT_RUN if DEFAULT_RUN in engine.runs and engine.runs[DEFAULT_RUN].ready else (ready[0].run_id if ready else None)
    examples = test_examples()
    example_choices = [(f"{e.utt_id} ({e.speaker}): {e.text[:60]}", e.utt_id) for e in examples.itertuples()]
    saved = {r.run_id: saved_predictions(r) for r in engine.runs.values()}
    saved = {k: v for k, v in saved.items() if v is not None}

    def load_example(utt_id):
        if not utt_id:
            return None, ""
        row = examples[examples["utt_id"] == utt_id].iloc[0]
        return row["audio"], row["text"]

    def on_transcribe(audio, run_id, decoding, ref):
        if not audio:
            raise gr.Error("Audio belum diisi")
        if not run_id:
            raise gr.Error("Run belum dipilih")
        result = engine.transcribe(audio, run_id, decoding)
        return result["text"], _info(result, run_id, decoding, ref)

    def on_compare(audio, run_ids, decoding, ref):
        if not audio:
            raise gr.Error("Audio belum diisi")
        rows = []
        for run_id in run_ids or []:
            result = engine.transcribe(audio, run_id, decoding)
            wer, cer = _scores(ref, result["text"])
            rows.append({"run": run_id, "hasil": result["text"], "WER (%)": wer, "CER (%)": cer,
                         "waktu (s)": round(result["seconds"], 2)})
        note = "" if normalize_hypothesis(ref or "") else "WER/CER tidak dihitung karena Referensi kosong (opsional)."
        return pd.DataFrame(rows, columns=["run", "hasil", "WER (%)", "CER (%)", "waktu (s)"]), note

    def on_saved(utt_id):
        if not utt_id:
            return None, "", pd.DataFrame()
        audio, ref = load_example(utt_id)
        rows = []
        for run_id, frame in saved.items():
            match = frame[frame["utt_id"].astype(str) == utt_id]
            if match.empty:
                continue
            hyp = str(match["hyp"].iloc[0])
            wer, cer = _scores(ref, hyp)
            rows.append({"run": run_id, "hasil": hyp, "WER (%)": wer, "CER (%)": cer})
        return audio, ref, pd.DataFrame(rows)

    with gr.Blocks(title="ASR Bahasa Sunda") as app:
        gr.Markdown("# ASR Bahasa Sunda\nQwen2-Audio-7B-Instruct + adapter QLoRA per run. "
                    + ("**Mode dry run: model tidak dimuat.**" if engine.dry_run else ""))

        # Transcription Tab
        with gr.Tab("Transkripsi"):
            with gr.Row():
                with gr.Column():
                    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                    example = gr.Dropdown(example_choices, value=None, label="Contoh test set")
                    ref = gr.Textbox(label="Referensi (opsional)")
                    run = gr.Dropdown(run_choices, value=default_run, label="Run")
                    decoding = gr.Radio(list(DECODINGS), value="greedy", label="Decoding")
                    button = gr.Button("Transkripsi", variant="primary")
                with gr.Column():
                    hyp = gr.Textbox(label="Hasil transkripsi", lines=4)
                    info = gr.Markdown()
            example.change(load_example, example, [audio, ref])
            button.click(on_transcribe, [audio, run, decoding, ref], [hyp, info])

        # Comparison Tab
        with gr.Tab("Bandingkan run"):
            with gr.Row():
                with gr.Column():
                    audio_cmp = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                    example_cmp = gr.Dropdown(example_choices, value=None, label="Contoh test set")
                    ref_cmp = gr.Textbox(label="Referensi (opsional)")
                    runs_cmp = gr.CheckboxGroup(run_choices, value=[r.run_id for r in ready], label="Run")
                    decoding_cmp = gr.Radio(list(DECODINGS), value="greedy", label="Decoding")
                    button_cmp = gr.Button("Bandingkan", variant="primary")
                with gr.Column():
                    table_cmp = gr.Dataframe(label="Hasil per run", wrap=True)
                    note_cmp = gr.Markdown()
            example_cmp.change(load_example, example_cmp, [audio_cmp, ref_cmp])
            button_cmp.click(on_compare, [audio_cmp, runs_cmp, decoding_cmp, ref_cmp], [table_cmp, note_cmp])

        # Saved Predictions Tab
        with gr.Tab("Hasil tersimpan"):
            gr.Markdown("Prediksi test (greedy) yang tersimpan dari tiap run, tanpa inferensi ulang.")
            utt = gr.Dropdown(example_choices, value=None, label="Ujaran test")
            audio_saved = gr.Audio(type="filepath", label="Audio", interactive=False)
            ref_saved = gr.Textbox(label="Referensi", interactive=False)
            table_saved = gr.Dataframe(label="Hasil per run", wrap=True)
            utt.change(on_saved, utt, [audio_saved, ref_saved, table_saved])
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo ASR Bahasa Sunda")
    parser.add_argument("--runs_dir", default=str(OUTPUT_RUNS))
    parser.add_argument("--dry_run", action="store_true", help="UI tanpa memuat model")
    parser.add_argument("--preload", action="store_true", help="muat base model sebelum UI dibuka")
    parser.add_argument("--share", action="store_true", help="buat link publik Gradio")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    engine = DemoEngine(args.runs_dir, dry_run=args.dry_run)
    print(f"[demo] {len(engine.runs)} run: {', '.join(r.run_id for r in engine.runs.values())}")
    if args.preload:
        engine.load_base()
    build_app(engine).queue(default_concurrency_limit=1).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
