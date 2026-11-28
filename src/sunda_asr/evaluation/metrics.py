"""Metrics: WER, CER per ujaran dan agregat"""

import jiwer
import pandas as pd

from sunda_asr.prepare.cleaning import normalize_text

ERROR_COLUMNS: list[str] = [
    "w_sub", "w_del", "w_ins", "w_ref",
    "c_sub", "c_del", "c_ins", "c_ref",
]


def score_pair(ref: str, hyp: str) -> dict[str, float]:
    """Menghitung jumlah substitusi, delesi, insersi kata dan karakter untuk satu ujaran.

    CER dihitung di level karakter termasuk spasi (perilaku default jiwer).
    """
    w = jiwer.process_words(ref, hyp)
    c = jiwer.process_characters(ref, hyp)
    w_ref = w.substitutions + w.deletions + w.hits
    c_ref = c.substitutions + c.deletions + c.hits
    return {
        "w_sub": w.substitutions, "w_del": w.deletions, "w_ins": w.insertions, "w_ref": w_ref,
        "c_sub": c.substitutions, "c_del": c.deletions, "c_ins": c.insertions, "c_ref": c_ref,
        "wer": (w.substitutions + w.deletions + w.insertions) / w_ref,
        "cer": (c.substitutions + c.deletions + c.insertions) / c_ref,
    }


def apply_word_map(text: str, word_map: dict[str, str]) -> str:
    """Mengganti kata sesuai pemetaan (mis. varian ejaan 'jeng' -> 'jeung')."""
    return " ".join(word_map.get(w, w) for w in text.split())


def utterance_metrics(predictions: pd.DataFrame, normalize: bool = True, word_map: dict[str, str] | None = None) -> pd.DataFrame:
    """WER dan CER per ujaran.

    ref dan hyp dinormalisasi ulang dengan normalize_text yang sama dengan cleaning
    (lowercase, tanpa tanda baca, é -> e) supaya perbandingan adil antar run.
    word_map (opsional) diterapkan ke ref dan hyp untuk analisis diagnostik varian ejaan.
    """
    df = predictions.copy()
    if normalize:
        df["ref"] = df["ref"].astype(str).map(normalize_text)
        df["hyp"] = df["hyp"].astype(str).map(normalize_text)
    if word_map:
        df["ref"] = df["ref"].map(lambda t: apply_word_map(t, word_map))
        df["hyp"] = df["hyp"].map(lambda t: apply_word_map(t, word_map))
    df = df[df["ref"].str.len() > 0].reset_index(drop=True)
    scores = pd.DataFrame([score_pair(r, h) for r, h in zip(df["ref"], df["hyp"])])
    return pd.concat([df, scores], axis=1)


def aggregate(utt: pd.DataFrame, by: list[str] | str) -> pd.DataFrame:
    """WER/CER agregat (corpus-level): total error / total kata atau karakter referensi.

    Juga menyertakan rincian S/D/I dalam persen dan rata-rata WER per ujaran.
    """
    by = [by] if isinstance(by, str) else list(by)
    g = utt.groupby(by, dropna=False)
    sums = g[ERROR_COLUMNS].sum()
    out = pd.DataFrame(index=sums.index)
    out["n_utt"] = g.size()
    out["n_words"] = sums["w_ref"]
    out["WER"] = (sums["w_sub"] + sums["w_del"] + sums["w_ins"]) / sums["w_ref"] * 100
    out["CER"] = (sums["c_sub"] + sums["c_del"] + sums["c_ins"]) / sums["c_ref"] * 100
    out["sub%"] = sums["w_sub"] / sums["w_ref"] * 100
    out["del%"] = sums["w_del"] / sums["w_ref"] * 100
    out["ins%"] = sums["w_ins"] / sums["w_ref"] * 100
    out["mean_utt_WER"] = g["wer"].mean() * 100
    out["SER"] = g["wer"].apply(lambda s: (s > 0).mean() * 100)  # sentence error rate
    return out.reset_index()


def summary_table(utt: pd.DataFrame) -> pd.DataFrame:
    """Tabel utama: satu baris per (run_id, decoding, split)."""
    return aggregate(utt, ["run_id", "decoding", "split"]).sort_values(["split", "run_id", "decoding"]).reset_index(drop=True)


def pivot_summary(summary: pd.DataFrame, metrics: tuple[str, ...] = ("WER", "CER")) -> pd.DataFrame:
    """Format lebar: baris (run_id, decoding), kolom metric x split (val, test)."""
    wide = summary.pivot_table(index=["run_id", "decoding"], columns="split", values=list(metrics))
    order = [s for s in ("val", "test") if s in wide.columns.get_level_values(1)]
    wide = wide.reindex(columns=pd.MultiIndex.from_product([list(metrics), order]))
    wide.columns = [f"{m}_{s}" for m, s in wide.columns]
    return wide.reset_index()


def select_best(summary: pd.DataFrame, split: str = "val", metric: str = "WER") -> pd.Series:
    """Memilih konfigurasi (run_id, decoding) terbaik berdasarkan val. Test hanya dilaporkan."""
    return summary[summary["split"] == split].sort_values([metric, "CER"]).iloc[0]


def breakdown(utt: pd.DataFrame, metadata: pd.DataFrame, by: list[str] | str, keys: tuple[str, ...] = ("run_id", "decoding", "split")) -> pd.DataFrame:
    """WER/CER per kelompok metadata (speaker, corpus, gender, topic, quality, ...)."""
    by = [by] if isinstance(by, str) else list(by)
    meta_cols = ["utt_id"] + [c for c in by if c in metadata.columns and c not in utt.columns]
    merged = utt.merge(metadata[meta_cols], on="utt_id", how="left")
    return aggregate(merged, list(keys) + by)
