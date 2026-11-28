"""Stats: uji statistik antar run

- Bootstrap confidence interval untuk WER/CER corpus-level (resampling ujaran atau penutur).
- Uji berpasangan antar dua sistem pada ujaran yang sama:
  * paired bootstrap (Bisani & Ney, 2004) untuk selisih WER/CER corpus-level,
  * Wilcoxon signed-rank pada jumlah error per ujaran.
- Koreksi Holm-Bonferroni untuk perbandingan berganda.
"""

import numpy as np
import pandas as pd
from scipy import stats as sps

_PREFIX = {"WER": "w", "CER": "c"}


def _errors_and_refs(utt: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    p = _PREFIX[metric]
    err = (utt[f"{p}_sub"] + utt[f"{p}_del"] + utt[f"{p}_ins"]).to_numpy(dtype=float)
    ref = utt[f"{p}_ref"].to_numpy(dtype=float)
    return err, ref


def _resample_index(n: int, n_boot: int, rng: np.random.Generator, groups: np.ndarray | None) -> list[np.ndarray]:
    """Indeks bootstrap. Jika groups diberikan, resampling dilakukan per cluster (misalnya per penutur)."""
    if groups is None:
        return list(rng.integers(0, n, size=(n_boot, n)))
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    return [np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(n_boot)]


def bootstrap_ci(utt: pd.DataFrame, metric: str = "WER", n_boot: int = 1000, alpha: float = 0.05,
                 group_col: str | None = None, seed: int = 42) -> tuple[float, float, float]:
    """(estimasi, batas bawah, batas atas) dalam persen untuk WER/CER corpus-level."""
    err, ref = _errors_and_refs(utt, metric)
    groups = utt[group_col].to_numpy() if group_col else None
    rng = np.random.default_rng(seed)
    boots = np.array([err[i].sum() / ref[i].sum() for i in _resample_index(len(err), n_boot, rng, groups)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return err.sum() / ref.sum() * 100, lo * 100, hi * 100


def summary_with_ci(utt: pd.DataFrame, keys: tuple[str, ...] = ("run_id", "decoding", "split"),
                    n_boot: int = 1000, group_col: str | None = None, seed: int = 42) -> pd.DataFrame:
    """Tabel WER/CER + 95% CI bootstrap untuk setiap (run_id, decoding, split)."""
    rows = []
    for key, part in utt.groupby(list(keys)):
        row = dict(zip(keys, key))
        for metric in ("WER", "CER"):
            est, lo, hi = bootstrap_ci(part, metric, n_boot=n_boot, group_col=group_col, seed=seed)
            row.update({metric: est, f"{metric}_lo": lo, f"{metric}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_test(utt_a: pd.DataFrame, utt_b: pd.DataFrame, metric: str = "WER", n_boot: int = 2000,
                seed: int = 42) -> dict[str, float]:
    """Membandingkan sistem B terhadap sistem A pada ujaran yang sama.

    delta = metric(B) - metric(A) dalam poin persen; negatif berarti B lebih baik.
    """
    a = utt_a.set_index("utt_id")
    b = utt_b.set_index("utt_id")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    err_a, ref = _errors_and_refs(a, metric)
    err_b, _ = _errors_and_refs(b, metric)

    delta = (err_b.sum() - err_a.sum()) / ref.sum() * 100
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    boot = (err_b[idx].sum(1) - err_a[idx].sum(1)) / ref[idx].sum(1) * 100
    p_boot = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))

    diff = err_b - err_a
    if np.any(diff != 0):
        p_wil = float(sps.wilcoxon(err_a, err_b, zero_method="wilcox").pvalue)
    else:
        p_wil = 1.0

    return {
        "n_utt": len(common),
        f"{metric}_A": err_a.sum() / ref.sum() * 100,
        f"{metric}_B": err_b.sum() / ref.sum() * 100,
        "delta": delta,
        "delta_lo": float(np.quantile(boot, 0.025)),
        "delta_hi": float(np.quantile(boot, 0.975)),
        "B_better": int((diff < 0).sum()),
        "B_worse": int((diff > 0).sum()),
        "tie": int((diff == 0).sum()),
        "p_bootstrap": p_boot,
        "p_wilcoxon": p_wil,
    }


def holm_correction(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Koreksi Holm-Bonferroni (step-down), mengembalikan p-value terkoreksi."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def _system(utt: pd.DataFrame, run_id: str, decoding: str, split: str) -> pd.DataFrame:
    part = utt[(utt["run_id"] == run_id) & (utt["decoding"] == decoding) & (utt["split"] == split)]
    if part.empty:
        raise KeyError(f"Tidak ada prediksi untuk {run_id}/{decoding}/{split}")
    return part


def compare_systems(utt: pd.DataFrame, pairs: list[tuple[tuple[str, str], tuple[str, str]]], split: str,
                    metric: str = "WER", alpha: float = 0.05, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Uji berpasangan untuk daftar pasangan ((run_A, dec_A), (run_B, dec_B)) + koreksi Holm."""
    rows = []
    for (run_a, dec_a), (run_b, dec_b) in pairs:
        res = paired_test(_system(utt, run_a, dec_a, split), _system(utt, run_b, dec_b, split), metric, n_boot, seed)
        rows.append({"A": f"{run_a}/{dec_a}", "B": f"{run_b}/{dec_b}", "split": split, "metric": metric, **res})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_wilcoxon_holm"] = holm_correction(out["p_wilcoxon"])
        out["p_bootstrap_holm"] = holm_correction(out["p_bootstrap"])
        out["significant"] = (out["p_wilcoxon_holm"] < alpha) & (out["p_bootstrap_holm"] < alpha)
    return out


def compare_to_baseline(utt: pd.DataFrame, baseline: tuple[str, str], others: list[tuple[str, str]], split: str,
                        metric: str = "WER", **kwargs) -> pd.DataFrame:
    """Setiap sistem di `others` dibandingkan dengan `baseline` (run_id, decoding)."""
    return compare_systems(utt, [(baseline, o) for o in others if o != baseline], split, metric, **kwargs)
