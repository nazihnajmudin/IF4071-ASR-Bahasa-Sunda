"""Report: tabel, figur, contoh prediksi, analisis kesalahan -> output/eval"""

import re
from collections import Counter
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from sunda_asr.common.io import write_csv
from sunda_asr.common.paths import OUTPUT_EVAL, ensure_dir

FIGURES_DIR: Path = OUTPUT_EVAL / "figures"
TABLES_DIR: Path = OUTPUT_EVAL / "tables"

_NON_LATIN = re.compile(r"[^\x00-\x7F]")


# ---------------------------------------------------------------------------
# Seleksi sistem
# ---------------------------------------------------------------------------

def system(utt: pd.DataFrame, run_id: str, decoding: str, split: str | None = None) -> pd.DataFrame:
    """Subset prediksi untuk satu sistem (run_id, decoding) dan opsional satu split."""
    mask = (utt["run_id"] == run_id) & (utt["decoding"] == decoding)
    if split is not None:
        mask &= utt["split"] == split
    return utt[mask]


def system_label(run_id: str, decoding: str) -> str:
    return f"{run_id}/{decoding}"


# ---------------------------------------------------------------------------
# Alignment kata
# ---------------------------------------------------------------------------

def word_alignment(utt: pd.DataFrame) -> pd.DataFrame:
    """Alignment Levenshtein level kata untuk setiap ujaran.

    Output satu baris per operasi: op (hit/sub/del/ins), ref_word, hyp_word, ditambah kunci sistem.
    Untuk sub/del/ins yang mencakup beberapa kata, tiap kata menjadi satu baris.
    """
    keys = [c for c in ("run_id", "decoding", "split", "utt_id") if c in utt.columns]
    rows: list[dict[str, Any]] = []
    for rec in utt[keys + ["ref", "hyp"]].itertuples(index=False):
        rec = rec._asdict()
        out = jiwer.process_words(rec["ref"], rec["hyp"])
        ref_w, hyp_w = out.references[0], out.hypotheses[0]
        base = {k: rec[k] for k in keys}
        for chunk in out.alignments[0]:
            r = ref_w[chunk.ref_start_idx:chunk.ref_end_idx]
            h = hyp_w[chunk.hyp_start_idx:chunk.hyp_end_idx]
            if chunk.type == "equal":
                rows += [{**base, "op": "hit", "ref_word": w, "hyp_word": w} for w in r]
            elif chunk.type == "substitute":
                rows += [{**base, "op": "sub", "ref_word": a, "hyp_word": b} for a, b in zip(r, h)]
            elif chunk.type == "delete":
                rows += [{**base, "op": "del", "ref_word": w, "hyp_word": ""} for w in r]
            elif chunk.type == "insert":
                rows += [{**base, "op": "ins", "ref_word": "", "hyp_word": w} for w in h]
    return pd.DataFrame(rows)


def top_substitutions(align: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Pasangan substitusi ref -> hyp yang paling sering, beserta jarak edit karakternya."""
    sub = align[align["op"] == "sub"]
    out = sub.groupby(["ref_word", "hyp_word"]).size().rename("count").reset_index()
    out["char_dist"] = [Levenshtein.distance(a, b) for a, b in zip(out["ref_word"], out["hyp_word"])]
    return out.sort_values("count", ascending=False).head(n).reset_index(drop=True)


def top_deletions_insertions(align: pd.DataFrame, n: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kata yang paling sering terhapus (deletion) dan tersisip (insertion)."""
    dels = align[align["op"] == "del"]["ref_word"].value_counts().head(n).rename_axis("word").reset_index(name="count")
    ins = align[align["op"] == "ins"]["hyp_word"].value_counts().head(n).rename_axis("word").reset_index(name="count")
    return dels, ins


def word_error_table(align: pd.DataFrame, min_count: int = 3, n: int = 25) -> pd.DataFrame:
    """Kata referensi yang paling sering salah dikenali (substitusi + delesi)."""
    ref_ops = align[align["op"].isin(["hit", "sub", "del"])]
    g = ref_ops.groupby("ref_word")["op"]
    out = pd.DataFrame({
        "count": g.size(),
        "errors": g.apply(lambda s: (s != "hit").sum()),
        "sub": g.apply(lambda s: (s == "sub").sum()),
        "del": g.apply(lambda s: (s == "del").sum()),
    })
    out["error_rate"] = out["errors"] / out["count"] * 100
    sub = ref_ops[ref_ops["op"] == "sub"]
    out["most_common_hyp"] = sub.groupby("ref_word")["hyp_word"].agg(lambda s: s.value_counts().index[0])
    out = out[out["count"] >= min_count].sort_values(["errors", "error_rate"], ascending=False)
    return out.head(n).reset_index()


# ---------------------------------------------------------------------------
# Kata jarang (frekuensi di train)
# ---------------------------------------------------------------------------

def train_word_counts(metadata: pd.DataFrame) -> Counter:
    """Frekuensi kata pada transkrip split train."""
    texts = metadata.loc[metadata["split"] == "train", "text"].astype(str)
    return Counter(w for t in texts for w in t.split())


def rare_word_analysis(align: pd.DataFrame, train_counts: Counter,
                       bins: tuple[int, ...] = (0, 1, 3, 10, 50)) -> pd.DataFrame:
    """Word error rate per kelompok frekuensi kata referensi di train (0 = OOV)."""
    ref_ops = align[align["op"].isin(["hit", "sub", "del"])].copy()
    ref_ops["train_freq"] = ref_ops["ref_word"].map(lambda w: train_counts.get(w, 0))
    edges = list(bins) + [np.inf]
    labels = ["0 (OOV)"] + [
        f"{lo}-{int(hi) - 1}" if hi - lo > 1 else f"{lo}" for lo, hi in zip(edges[1:-2], edges[2:-1])
    ] + [f">={edges[-2]}"]
    ref_ops["freq_bucket"] = pd.cut(ref_ops["train_freq"], bins=[-1] + [b for b in edges[1:]], labels=labels, right=False)
    keys = [c for c in ("run_id", "decoding", "split") if c in ref_ops.columns]
    g = ref_ops.groupby(keys + ["freq_bucket"], observed=False)["op"]
    out = pd.DataFrame({"tokens": g.size(), "errors": g.apply(lambda s: (s != "hit").sum())})
    out["word_error_rate"] = out["errors"] / out["tokens"].replace(0, np.nan) * 100
    return out.reset_index()


# ---------------------------------------------------------------------------
# Metadata: quality, noise, durasi
# ---------------------------------------------------------------------------

def note_category(note: str) -> str:
    """Mengelompokkan catatan quality control ke kategori kondisi rekaman."""
    n = str(note).lower()
    if not n.strip():
        return "bersih (tanpa catatan)"
    if "noise" in n or "fan" in n or "bising" in n:
        return "noise latar"
    if "popping" in n or "clipping" in n or "mic" in n:
        return "gangguan mikrofon"
    if "ended" in n or "terpotong" in n or "cut" in n:
        return "audio terpotong"
    if "unclear" in n or "uncleared" in n or "pronoun" in n:
        return "pelafalan tidak jelas"
    return "lainnya"


def add_metadata_features(metadata: pd.DataFrame,
                          duration_bins: tuple[float, ...] = (0, 2, 4, 6, 10, np.inf)) -> pd.DataFrame:
    """Menambah kolom turunan: note_category, duration_bucket, ref_words_bucket."""
    meta = metadata.copy()
    meta["note_category"] = meta["note"].map(note_category)
    labels = [f"{a:g}-{b:g}s" if np.isfinite(b) else f">={a:g}s" for a, b in zip(duration_bins[:-1], duration_bins[1:])]
    meta["duration_bucket"] = pd.cut(meta["duration"], bins=list(duration_bins), labels=labels, right=False)
    n_words = meta["text"].astype(str).str.split().str.len()
    meta["length_bucket"] = pd.cut(n_words, bins=[0, 3, 6, 10, 20, np.inf], labels=["1-3", "4-6", "7-10", "11-20", ">20"], right=True)
    return meta


# ---------------------------------------------------------------------------
# Bahasa lisan vs tulisan, halusinasi ALM
# ---------------------------------------------------------------------------

def segmentation_analysis(utt: pd.DataFrame) -> pd.DataFrame:
    """Mengukur kesalahan yang hanya berupa pemisahan/penggabungan kata (mis. 'kesang na' vs 'kesangna').

    - seg_only_utts: ujaran salah, tetapi benar jika spasi dihapus.
    - CER_nospace: CER tanpa spasi, yaitu error ejaan murni.
    """
    rows = []
    keys = ["run_id", "decoding", "split"]
    for key, part in utt.groupby(keys):
        ref_ns = part["ref"].str.replace(" ", "", regex=False)
        hyp_ns = part["hyp"].str.replace(" ", "", regex=False)
        wrong = part["wer"] > 0
        seg_only = wrong & (ref_ns == hyp_ns)
        dist = sum(Levenshtein.distance(a, b) for a, b in zip(ref_ns, hyp_ns))
        rows.append({**dict(zip(keys, key)),
                     "wrong_utts": int(wrong.sum()),
                     "seg_only_utts": int(seg_only.sum()),
                     "seg_only_%_of_wrong": seg_only.sum() / max(1, wrong.sum()) * 100,
                     "CER_nospace": dist / ref_ns.str.len().sum() * 100})
    return pd.DataFrame(rows)


def near_miss_substitutions(align: pd.DataFrame, max_dist: int = 1) -> pd.DataFrame:
    """Proporsi substitusi yang hanya berbeda <= max_dist karakter (variasi ejaan / lafal lisan)."""
    sub = align[align["op"] == "sub"].copy()
    sub["char_dist"] = [Levenshtein.distance(a, b) for a, b in zip(sub["ref_word"], sub["hyp_word"])]
    keys = [c for c in ("run_id", "decoding", "split") if c in sub.columns]
    g = sub.groupby(keys)
    out = pd.DataFrame({"substitutions": g.size(), "near_miss": g["char_dist"].apply(lambda s: (s <= max_dist).sum())})
    out["near_miss_%"] = out["near_miss"] / out["substitutions"] * 100
    return out.reset_index()


def variant_usage(metadata: pd.DataFrame, words: list[str], by: str = "speaker") -> pd.DataFrame:
    """Jumlah kemunculan kata (varian ejaan) di transkrip referensi per penutur/kelompok."""
    tokens = metadata["text"].astype(str).str.split()
    counts = pd.DataFrame({w: tokens.map(lambda t, w=w: t.count(w)) for w in words})
    counts[by] = metadata[by].values
    out = counts.groupby(by)[words].sum()
    return out[out.sum(axis=1) > 0].reset_index()


def _has_repetition(text: str, n: int = 2, times: int = 3) -> bool:
    words = text.split()
    for i in range(len(words) - n * times + 1):
        gram = words[i:i + n]
        if all(words[i + k * n:i + (k + 1) * n] == gram for k in range(times)):
            return True
    return False


def hallucination_analysis(utt: pd.DataFrame) -> pd.DataFrame:
    """Gejala khas audio-language model: output non-Latin, kosong, terlalu panjang, atau berulang."""
    df = utt.copy()
    df["non_latin"] = df["hyp"].map(lambda t: bool(_NON_LATIN.search(t)))
    df["empty"] = df["hyp"].str.strip() == ""
    n_ref = df["ref"].str.split().str.len()
    n_hyp = df["hyp"].str.split().str.len()
    df["too_long"] = n_hyp > 2 * n_ref + 3
    df["repetition"] = df["hyp"].map(_has_repetition)
    g = df.groupby(["run_id", "decoding", "split"])
    out = g[["non_latin", "empty", "too_long", "repetition"]].sum().astype(int)
    out["n_utt"] = g.size()
    out["insertion_share_%"] = g["w_ins"].sum() / (g["w_sub"].sum() + g["w_del"].sum() + g["w_ins"].sum()) * 100
    return out.reset_index()


# ---------------------------------------------------------------------------
# Contoh prediksi
# ---------------------------------------------------------------------------

def select_examples(utt_sys: pd.DataFrame, n_each: int = 3, seed: int = 42) -> pd.DataFrame:
    """Contoh hasil pengenalan: benar sempurna, error sedang, dan error terbesar (tabel spesifikasi)."""
    df = utt_sys[utt_sys["ref"].str.split().str.len() >= 3]
    perfect = df[df["wer"] == 0].sample(min(n_each, (df["wer"] == 0).sum()), random_state=seed)
    mid = df[(df["wer"] > 0.15) & (df["wer"] < 0.6)].sample(min(n_each, ((df["wer"] > 0.15) & (df["wer"] < 0.6)).sum()), random_state=seed)
    worst = df.sort_values(["wer", "cer"], ascending=False).head(n_each)
    out = pd.concat([perfect.assign(kategori="benar"), mid.assign(kategori="sebagian salah"), worst.assign(kategori="paling salah")])
    return examples_table(out)


def examples_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Format tabel contoh sesuai spesifikasi: Ujaran, Referensi, Prediksi, WER, CER."""
    cols = {"utt_id": "Ujaran", "ref": "Transkripsi Referensi", "hyp": "Prediksi Model"}
    out = rows.rename(columns=cols)
    out["WER"] = (rows["wer"] * 100).round(1)
    out["CER"] = (rows["cer"] * 100).round(1)
    keep = (["kategori"] if "kategori" in rows else []) + list(cols.values()) + ["WER", "CER"]
    return out[keep].reset_index(drop=True)


def side_by_side(utt: pd.DataFrame, systems: list[tuple[str, str]], utt_ids: list[str], split: str) -> pd.DataFrame:
    """Prediksi beberapa sistem untuk ujaran yang sama (mis. zero-shot vs fine-tuning)."""
    base = None
    for run_id, dec in systems:
        part = system(utt, run_id, dec, split).set_index("utt_id").loc[utt_ids]
        label = system_label(run_id, dec)
        cols = pd.DataFrame({label: part["hyp"], f"WER {label}": (part["wer"] * 100).round(1)})
        if base is None:
            base = part[["ref"]].rename(columns={"ref": "Transkripsi Referensi"})
        base = base.join(cols)
    return base.reset_index().rename(columns={"utt_id": "Ujaran"})


# ---------------------------------------------------------------------------
# Figur
# ---------------------------------------------------------------------------

def _save(fig: Any, name: str, out_dir: Path) -> Path:
    path = ensure_dir(Path(out_dir)) / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


def plot_summary(summary: pd.DataFrame, out_dir: Path = FIGURES_DIR, name: str = "wer_cer_per_run") -> Any:
    """Bar chart WER dan CER per sistem untuk val dan test."""
    import matplotlib.pyplot as plt

    df = summary.copy()
    df["system"] = df["run_id"] + "\n" + df["decoding"]
    systems = df.drop_duplicates("system")["system"].tolist()
    splits = [s for s in ("val", "test") if s in df["split"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(systems) * 1.3), 4.5), sharey=False)
    x = np.arange(len(systems))
    width = 0.8 / len(splits)
    for ax, metric in zip(axes, ("WER", "CER")):
        for i, split in enumerate(splits):
            vals = df[df["split"] == split].set_index("system").reindex(systems)[metric]
            bars = ax.bar(x + (i - (len(splits) - 1) / 2) * width, vals, width, label=split)
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_xticks(x, systems, fontsize=7, rotation=45, ha="right")
        ax.set_ylabel(f"{metric} (%)")
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    _save(fig, name, out_dir)
    return fig


def plot_history(runs: dict[str, dict[str, Any]], out_dir: Path = FIGURES_DIR, name: str = "training_loss") -> Any:
    """Kurva train loss dan eval loss untuk setiap run fine-tuning."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for run_id, run in runs.items():
        hist = run.get("history")
        if hist is None or hist.empty:
            continue
        tr = hist.dropna(subset=["loss"]) if "loss" in hist else hist.iloc[0:0]
        ev = hist.dropna(subset=["eval_loss"]) if "eval_loss" in hist else hist.iloc[0:0]
        axes[0].plot(tr["step"], tr["loss"], label=run_id, lw=1.2)
        if not ev.empty:
            axes[1].plot(ev["step"], ev["eval_loss"], marker="o", label=run_id, lw=1.2)
    for ax, title in zip(axes, ("Train loss", "Eval loss (val subset)")):
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, name, out_dir)
    return fig


def plot_heatmap(table: pd.DataFrame, index: str, columns: str, values: str = "WER",
                 out_dir: Path = FIGURES_DIR, name: str = "heatmap", title: str | None = None) -> Any:
    """Heatmap metrik (mis. WER per speaker x sistem)."""
    import matplotlib.pyplot as plt

    pv = table.pivot_table(index=index, columns=columns, values=values, observed=False)
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * pv.shape[1], 0.8 + 0.45 * pv.shape[0]))
    im = ax.imshow(pv.to_numpy(dtype=float), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(pv.shape[1]), [str(c) for c in pv.columns], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(pv.shape[0]), [str(i) for i in pv.index], fontsize=8)
    for (i, j), v in np.ndenumerate(pv.to_numpy(dtype=float)):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanmean(pv.to_numpy(dtype=float)) else "black")
    fig.colorbar(im, ax=ax, label=f"{values} (%)")
    ax.set_title(title or f"{values}: {index} x {columns}")
    fig.tight_layout()
    _save(fig, name, out_dir)
    return fig


def plot_bars(table: pd.DataFrame, x: str, y: str, hue: str | None = None, out_dir: Path = FIGURES_DIR,
              name: str = "bars", title: str | None = None, ylabel: str | None = None) -> Any:
    """Bar chart sederhana, opsional dikelompokkan menurut `hue`."""
    import matplotlib.pyplot as plt

    pv = table.pivot_table(index=x, columns=hue, values=y, observed=False) if hue else table.set_index(x)[[y]]
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(pv) * max(1, pv.shape[1]) * 0.5), 4))
    pv.plot.bar(ax=ax, rot=30, width=0.8)
    ax.set_ylabel(ylabel or y)
    ax.set_xlabel(x)
    ax.set_title(title or f"{y} per {x}")
    ax.grid(axis="y", alpha=0.3)
    if hue:
        ax.legend(fontsize=7, title=hue)
    else:
        ax.get_legend().remove() if ax.get_legend() else None
    fig.tight_layout()
    _save(fig, name, out_dir)
    return fig


# ---------------------------------------------------------------------------
# Ekspor tabel
# ---------------------------------------------------------------------------

def _latex_escape(value: Any) -> str:
    text = f"{value:.2f}" if isinstance(value, (float, np.floating)) else str(value)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")):
        text = text.replace(a, b)
    return text


def to_latex(df: pd.DataFrame, caption: str = "", label: str = "") -> str:
    """Tabel LaTeX booktabs sederhana (tanpa dependensi jinja2)."""
    cols = "l" * len(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{_latex_escape(caption)}}}" if caption else "", rf"\label{{{label}}}" if label else "",
             r"\resizebox{\columnwidth}{!}{%", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(_latex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(_latex_escape(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(line for line in lines if line)


def save_table(df: pd.DataFrame, name: str, out_dir: Path = TABLES_DIR, latex: bool = True,
               caption: str = "", round_to: int = 2) -> Path:
    """Simpan tabel ke CSV (dan .tex untuk laporan)."""
    out_dir = ensure_dir(Path(out_dir))
    rounded = df.round(round_to)
    path = write_csv(rounded, out_dir / f"{name}.csv")
    if latex:
        (out_dir / f"{name}.tex").write_text(to_latex(rounded, caption=caption, label=f"tab:{name}"), encoding="utf-8")
    return path


def _markdown(df: pd.DataFrame, round_to: int = 2) -> str:
    df = df.round(round_to)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def write_summary_markdown(sections: list[tuple[str, str | pd.DataFrame]], path: Path = OUTPUT_EVAL / "README.md",
                           title: str = "Hasil Evaluasi ASR Bahasa Sunda") -> Path:
    """Ringkasan hasil evaluasi dalam Markdown: daftar (judul, teks atau DataFrame)."""
    parts = [f"# {title}", "", "Dihasilkan otomatis oleh `src/notebooks/eval.ipynb`. Jangan diedit manual.", ""]
    for heading, content in sections:
        parts += [f"## {heading}", "", content if isinstance(content, str) else _markdown(content), ""]
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
