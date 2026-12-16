"""
Step 4: Full statistical analysis of multi-LLM, multi-run CI diagnosis experiments.
- Reads all predictions_{index_tag}_*.jsonl files
- Derives exact P4 (Evidence-Quality Gated RAG) from B1 (Q < tau) and P3 (Q >= tau)
- Sweeps gating threshold tau in [0.35..0.90] for Pareto accuracy-coverage analysis
- Computes mean ± std across runs, exact paired McNemar's tests, 95% bootstrap CIs,
  per-category F1, code-diff verified subset metrics, and retrieval diversity stats
- Generates 300-DPI IEEE figures ready to embed in the Word manuscript

Usage:
    uv run python -m src.analyze --index-tag balanced --gate-tau 0.60
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = DATA_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "Testing",
    "Compilation",
    "Environment/Configuration",
    "Quality",
    "GitHub Issues",
]

CONFIG_ORDER = ["B1", "B2", "P1", "P2", "P3", "P4"]
TAU_SWEEP = [0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]


def mcnemar_exact(correct_a: list[bool], correct_b: list[bool]) -> dict[str, Any]:
    b = sum(1 for a_ok, b_ok in zip(correct_a, correct_b) if a_ok and not b_ok)
    c = sum(1 for a_ok, b_ok in zip(correct_a, correct_b) if not a_ok and b_ok)
    n = b + c
    p_val = float(binomtest(min(b, c), n, 0.5).pvalue) if n > 0 else 1.0
    return {
        "a_only": b,
        "b_only": c,
        "discordant": n,
        "p_value": round(p_val, 5),
        "significant_05": p_val < 0.05,
    }


def bootstrap_ci(correct_flags: list[bool], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(correct_flags, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1) * 100.0
    return round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)


def derive_p4_rows(b1_rows: list[dict[str, Any]], p3_rows: list[dict[str, Any]], tau: float) -> list[dict[str, Any]]:
    """Construct exact P4 (Evidence-Quality Gated RAG) rows for a given (model, run_idx)."""
    b1_map = {r["job_id"]: r for r in b1_rows}
    p3_map = {r["job_id"]: r for r in p3_rows}
    common_ids = sorted(set(b1_map) & set(p3_map))
    out = []
    for jid in common_ids:
        r_b1 = b1_map[jid]
        r_p3 = p3_map[jid]
        q = float(r_p3.get("evidence_quality", 0.0))
        if q < tau:
            rec = dict(r_b1)
            rec["config"] = "P4"
            rec["gated_fallback"] = True
            rec["evidence_quality"] = q
        else:
            rec = dict(r_p3)
            rec["config"] = "P4"
            rec["gated_fallback"] = False
            rec["evidence_quality"] = q
        out.append(rec)
    return out


def compute_run_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    y_true = [r["true_category"] for r in rows]
    y_pred = [r["pred_category"] for r in rows]
    correct_flags = [bool(r["correct"]) for r in rows]
    correct = sum(correct_flags)
    abstentions = sum(1 for r in rows if r["abstained"])
    answered = n - abstentions
    answered_correct = sum(1 for r in rows if not r["abstained"] and r["correct"])

    macro_f1 = float(f1_score(y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0))
    per_cat_f1 = {
        cat: round(float(val), 4)
        for cat, val in zip(CATEGORIES, f1_score(y_true, y_pred, labels=CATEGORIES, average=None, zero_division=0))
    }

    by_incident: dict[int, list[bool]] = defaultdict(list)
    for r in rows:
        by_incident[r["run_id"]].append(bool(r["correct"]))
    inc_correct = sum(1 for flags in by_incident.values() if all(flags))
    inc_total = len(by_incident)

    diff_rows = [r for r in rows if r.get("has_fixing_diff")]
    diff_acc = round(sum(1 for r in diff_rows if r["correct"]) / len(diff_rows) * 100.0, 2) if diff_rows else None
    diff_abst = sum(1 for r in diff_rows if r["abstained"])

    all_ret_repos = [repo for r in rows for repo in (r.get("retrieved_repos") or [])]
    top2_share = 0.0
    if all_ret_repos:
        top2 = sum(cnt for _, cnt in Counter(all_ret_repos).most_common(2))
        top2_share = round(top2 / len(all_ret_repos) * 100.0, 2)

    gated_rate = round(sum(1 for r in rows if r.get("gated_fallback")) / max(n, 1) * 100.0, 2)
    ci_lo, ci_hi = bootstrap_ci(correct_flags)

    return {
        "n_jobs": n,
        "correct": correct,
        "overall_acc": round(correct / max(n, 1) * 100.0, 2),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "macro_f1": round(macro_f1, 4),
        "abstentions": abstentions,
        "answered": answered,
        "coverage": round(answered / max(n, 1) * 100.0, 2),
        "answered_acc": round(answered_correct / max(answered, 1) * 100.0, 2),
        "incident_acc": round(inc_correct / max(inc_total, 1) * 100.0, 2),
        "incident_total": inc_total,
        "median_latency_s": round(float(np.median([r["latency_s"] for r in rows])), 3),
        "diff_subset_n": len(diff_rows),
        "diff_subset_acc": diff_acc,
        "diff_subset_abst": diff_abst,
        "top2_repo_share_pct": top2_share,
        "gated_fallback_pct": gated_rate,
        "per_cat_f1": per_cat_f1,
    }


def load_all_predictions(index_tag: str) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(RESULTS_DIR.glob(f"predictions_{index_tag}*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def plot_figures(summary: dict[str, Any], index_tag: str) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })

    models = list(summary["models"].keys())
    if not models:
        return
    configs = [c for c in CONFIG_ORDER if any(c in summary["models"][m] for m in models)]
    x = np.arange(len(configs))
    bar_w = 0.74 / max(len(models), 1)
    palette = ["#235789", "#DD6B20", "#2F855A", "#805AD5"]

    # Figure 1 (Results): 2x2 Multi-LLM comparison across B1..P4
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5), dpi=300)
    panels = [
        (axes[0, 0], "overall_acc", "(a) Overall Job Accuracy (%)", "Accuracy (%)", None),
        (axes[0, 1], "macro_f1", "(b) Macro-F1 Score", "Macro-F1", None),
        (axes[1, 0], "coverage", "(c) Prediction Coverage (%)", "Coverage (%)", (50, 105)),
        (axes[1, 1], "answered_acc", "(d) Answered-Job Accuracy (%)", "Accuracy (%)", None),
    ]
    for ax, key, title, ylabel, ylim in panels:
        for m_i, m in enumerate(models):
            means = [summary["models"][m].get(c, {}).get(f"{key}_mean", 0.0) for c in configs]
            stds = [summary["models"][m].get(c, {}).get(f"{key}_std", 0.0) for c in configs]
            short_m = m.replace("gemini-", "Gem-").replace("gemma-", "Gemma-")
            ax.bar(
                x + (m_i - (len(models) - 1) / 2) * bar_w,
                means,
                bar_w,
                yerr=stds if any(s > 0 for s in stds) else None,
                capsize=2.5,
                label=short_m,
                color=palette[m_i % len(palette)],
                zorder=3,
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(configs)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_axisbelow(True)
    axes[1, 0].set_xlabel("Configuration")
    axes[1, 1].set_xlabel("Configuration")
    axes[0, 0].legend(fontsize=8, frameon=True, loc="lower right")
    plt.tight_layout(pad=1.2)
    f1 = FIG_DIR / f"fig_multi_llm_{index_tag}.png"
    plt.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", f1)

    # Figure 2: P4 Gating Threshold Sensitivity Sweep (tau vs Accuracy & Coverage)
    if summary.get("tau_sweep"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=300)
        for m_i, m in enumerate(models):
            sweep = summary["tau_sweep"].get(m, [])
            if not sweep:
                continue
            taus = [s["tau"] for s in sweep]
            accs = [s["overall_acc"] for s in sweep]
            covs = [s["coverage"] for s in sweep]
            short_m = m.replace("gemini-", "Gem-").replace("gemma-", "Gemma-")
            ax1.plot(taus, accs, marker="o", linewidth=1.8, markersize=4.5, label=short_m, color=palette[m_i % len(palette)])
            ax2.plot(taus, covs, marker="s", linewidth=1.8, markersize=4.5, label=short_m, color=palette[m_i % len(palette)])
        ax1.axvline(summary["gate_tau"], color="#C53030", linestyle=":", linewidth=1.3, label=f"Selected τ={summary['gate_tau']}")
        ax2.axvline(summary["gate_tau"], color="#C53030", linestyle=":", linewidth=1.3, label=f"Selected τ={summary['gate_tau']}")
        ax1.set_title("(a) P4 Overall Accuracy vs. Gate Threshold τ")
        ax1.set_xlabel("Evidence Quality Threshold (τ)")
        ax1.set_ylabel("Overall Accuracy (%)")
        ax1.legend(fontsize=7.8, frameon=True)
        ax2.set_title("(b) P4 Prediction Coverage vs. Gate Threshold τ")
        ax2.set_xlabel("Evidence Quality Threshold (τ)")
        ax2.set_ylabel("Coverage (%)")
        ax2.legend(fontsize=7.8, frameon=True)
        plt.tight_layout(pad=1.2)
        f2 = FIG_DIR / f"fig_gating_sweep_{index_tag}.png"
        plt.savefig(f2, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved:", f2)


def analyze(index_tag: str, gate_tau: float) -> None:
    rows = load_all_predictions(index_tag)
    if not rows:
        raise SystemExit(f"No prediction files found matching predictions_{index_tag}*.jsonl")

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["model"], r["config"], int(r["run_idx"]))].append(r)

    models = sorted({r["model"] for r in rows})
    summary: dict[str, Any] = {
        "index_tag": index_tag,
        "gate_tau": gate_tau,
        "models": {},
        "mcnemar_tests": {},
        "tau_sweep": {},
    }

    for m in models:
        summary["models"][m] = {}
        summary["mcnemar_tests"][m] = {}

        # Derive exact P4 rows for every run where both B1 and P3 exist
        run_ids_all = sorted({ri for (mm, cc, ri) in grouped if mm == m})
        for ri in run_ids_all:
            if (m, "B1", ri) in grouped and (m, "P3", ri) in grouped:
                grouped[(m, "P4", ri)] = derive_p4_rows(grouped[(m, "B1", ri)], grouped[(m, "P3", ri)], gate_tau)

        configs_present = [c for c in CONFIG_ORDER if any((m, c, ri) in grouped for ri in run_ids_all)]
        for c in configs_present:
            c_runs = [ri for ri in run_ids_all if (m, c, ri) in grouped]
            per_run = [compute_run_metrics(grouped[(m, c, ri)]) for ri in c_runs]
            agg: dict[str, Any] = {
                "runs": len(c_runs),
                "n_jobs": per_run[0]["n_jobs"],
                "ci95_lo": per_run[0]["ci95_lo"],
                "ci95_hi": per_run[0]["ci95_hi"],
            }
            for metric in (
                "overall_acc",
                "macro_f1",
                "abstentions",
                "coverage",
                "answered_acc",
                "incident_acc",
                "median_latency_s",
                "gated_fallback_pct",
                "top2_repo_share_pct",
            ):
                vals = [r[metric] for r in per_run]
                agg[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{metric}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

            diff_vals = [r["diff_subset_acc"] for r in per_run if r["diff_subset_acc"] is not None]
            if diff_vals:
                agg["diff_subset_acc_mean"] = round(float(np.mean(diff_vals)), 2)
                agg["diff_subset_n"] = per_run[0]["diff_subset_n"]
                agg["diff_subset_abst_mean"] = round(float(np.mean([r["diff_subset_abst"] for r in per_run])), 2)

            # Mean per-category F1 across runs
            agg["per_cat_f1_mean"] = {
                cat: round(float(np.mean([r["per_cat_f1"][cat] for r in per_run])), 4) for cat in CATEGORIES
            }
            summary["models"][m][c] = agg

        # Paired McNemar's tests across all key comparisons
        pairs = [("B1", "B2"), ("B2", "P1"), ("B2", "P2"), ("P2", "P3"), ("P4", "B1"), ("P4", "B2"), ("P4", "P3")]
        for ca, cb in pairs:
            if ca not in configs_present or cb not in configs_present:
                continue
            map_a = {
                (ri, r["job_id"]): r["correct"]
                for ri in run_ids_all
                if (m, ca, ri) in grouped
                for r in grouped[(m, ca, ri)]
            }
            map_b = {
                (ri, r["job_id"]): r["correct"]
                for ri in run_ids_all
                if (m, cb, ri) in grouped
                for r in grouped[(m, cb, ri)]
            }
            common = sorted(set(map_a) & set(map_b))
            if common:
                summary["mcnemar_tests"][m][f"{ca}_vs_{cb}"] = mcnemar_exact(
                    [map_a[k] for k in common], [map_b[k] for k in common]
                )

        # Tau sweep for P4
        sweep_out = []
        valid_p4_runs = [ri for ri in run_ids_all if (m, "B1", ri) in grouped and (m, "P3", ri) in grouped]
        if valid_p4_runs:
            for tau in TAU_SWEEP:
                rm = [compute_run_metrics(derive_p4_rows(grouped[(m, "B1", ri)], grouped[(m, "P3", ri)], tau)) for ri in valid_p4_runs]
                sweep_out.append({
                    "tau": tau,
                    "overall_acc": round(float(np.mean([x["overall_acc"] for x in rm])), 2),
                    "macro_f1": round(float(np.mean([x["macro_f1"] for x in rm])), 4),
                    "coverage": round(float(np.mean([x["coverage"] for x in rm])), 2),
                    "answered_acc": round(float(np.mean([x["answered_acc"] for x in rm])), 2),
                    "fallback_pct": round(float(np.mean([x["gated_fallback_pct"] for x in rm])), 1),
                })
        summary["tau_sweep"][m] = sweep_out

    out_json = RESULTS_DIR / f"summary_{index_tag}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_json}")
    plot_figures(summary, index_tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-tag", type=str, default="balanced")
    parser.add_argument("--gate-tau", type=float, default=0.60)
    args = parser.parse_args()
    analyze(args.index_tag, args.gate_tau)
