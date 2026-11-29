"""Draw every figure of the phase-7 report from saved result files (spec 021, plan phase 7 Part B).

Usage::

    python scripts/make_report_figures.py [--results results] [--out results/summaries/figures]

Reads only files that earlier phases wrote, so no model and no torch is needed:

* phase 3: each headline run's ``eval/test_id/{report,robustness}.json`` under
  ``results/kaggle-p3-s{3,4}/results/robust/`` and ``metrics.jsonl`` of the training runs;
  ``results/summaries/phase3_table.md`` sections 3 and 4 (validation runs, paired bootstrap);
* phase 4: ``results/phase4/<run>/eval/phase4.json``;
* phase 5: ``results/phase5/<run>/{drift,drift_monitor}.json`` and
  ``results/phase5/efficiency.json``.

Writes one SVG per figure into ``--out`` (text kept as text, so the files are small and
diffable). ``docs/report/report.md`` embeds them. matplotlib is the only plotting dependency.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order (one colour per model, never re-assigned by rank).
C = {
    "ssl": "#2a78d6", "scr": "#eb6834", "gru": "#1baf7a", "b5": "#eda100",
    "b2": "#e87ba4", "dflt": "#6250d6", "red": "#e34948",
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

NAMES = {
    "ssl": "PAT tuned, SSL init", "scr": "PAT tuned, scratch", "gru": "B3 GRU",
    "b5": "B5 PAT (full flow)", "b2": "B2 CNN (per-K)", "dflt": "PAT default, SSL init",
}
GROUP = {
    "ssl": "ft-pat-ssl_tuned-d1open", "scr": "ft-pat-tuned-d1open", "gru": "bl-gru-main-d1open",
    "b5": "bl-pat-main-d1open", "b2": "bl-cnn-main-d1open", "dflt": "ft-pat-ssl-d1open",
}
THREE_SEEDS = ("ssl", "scr", "gru")


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "semibold",
        "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
        "svg.fonttype": "none", "svg.hashsalt": "adl-etc", "figure.dpi": 100,
    })


class Figures:
    """One method per figure; each returns the file name it wrote."""

    def __init__(self, results: Path, out: Path) -> None:
        self.r = results
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self._val_rows = _md_section(results / "summaries" / "phase3_table.md", "## 3.")
        self._boot_rows = _md_section(results / "summaries" / "phase3_table.md", "## 4.")

    # ------------------------------------------------------------------ helpers
    def _save(self, fig: Any, name: str) -> str:
        fig.tight_layout()
        path = self.out / f"{name}.svg"
        fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)
        return path.name

    def _eval(self, key: str, fname: str) -> list[dict[str, Any]]:
        seeds = (0, 1, 2) if key in THREE_SEEDS else (0,)
        base = "kaggle-p3-s4" if key in THREE_SEEDS else "kaggle-p3-s3"
        return [
            _jload(self.r / base / "results/robust" / f"{GROUP[key]}-s{s}" / "eval/test_id" / fname)
            for s in seeds
        ]

    def _p4(self, key: str) -> list[dict[str, Any]]:
        return [_jload(self.r / "phase4" / f"{GROUP[key]}-s{s}" / "eval/phase4.json")
                for s in range(3)]

    def _p5(self, key: str, fname: str) -> list[dict[str, Any]]:
        return [_jload(self.r / "phase5" / f"{GROUP[key]}-s{s}" / fname) for s in range(3)]

    def _val_auc(self, group: str) -> float:
        for row in self._val_rows:
            if row["run group"].strip("`") == group:
                return float(row["AUC_K"].split()[0])
        raise KeyError(f"{group} not in phase3_table.md section 3")

    # ------------------------------------------------------------------ phase 3
    def p3_acc_vs_k(self) -> str:
        fig, ax = plt.subplots(figsize=(7.2, 3.1))
        for key in ("ssl", "scr", "gru", "b5", "b2"):
            reps = self._eval(key, "report.json")
            ks = sorted(int(k) for k in reps[0]["acc_at_k"])
            m = np.array([[r["acc_at_k"][str(k)] for k in ks] for r in reps]) * 100
            ax.plot(ks, m.mean(0), "--" if key == "b2" else "-", color=C[key], label=NAMES[key],
                    marker="o" if key == "b2" else None, ms=4)
            if len(reps) > 1:
                ax.fill_between(ks, m.min(0), m.max(0), color=C[key], alpha=0.15, lw=0)
        ax.axvspan(1, 8, color="#f3f2ee", zorder=0)
        ax.text(4.5, 4, "early zone (K ≤ 8)", ha="center", color=INK2, fontsize=8)
        ax.set(xlabel="packets seen so far (K)", ylabel="accuracy on known apps (%)",
               xlim=(1, 30), ylim=(0, 100), title="Accuracy after each packet, test weeks 31-34")
        ax.legend(loc="lower right")
        return self._save(fig, "p3_acc_vs_k")

    def p3_acc_zoom(self) -> str:
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ks = list(range(1, 9))
        for key in THREE_SEEDS:
            reps = self._eval(key, "report.json")
            m = np.array([[r["acc_at_k"][str(k)] for k in ks] for r in reps]) * 100
            ax.errorbar(ks, m.mean(0), yerr=m.std(0, ddof=1), color=C[key], label=NAMES[key],
                        marker="o", ms=5, capsize=3, lw=2)
        ax.set(xlabel="packets seen so far (K)", ylabel="accuracy (%)",
               title="The first 8 packets (mean ± std over 3 seeds)")
        ax.legend(loc="lower right")
        return self._save(fig, "p3_acc_zoom")

    def p3_ssl_gain(self) -> str:
        rows = [r for r in self._boot_rows if r["Pair (scratch → SSL)"] == "`tuned` → `ssl_tuned`"]
        gains = {int(r["seed"]): [_lead(r[c]) for c in ("Δ acc@1", "Δ acc@3", "Δ acc@5")]
                 for r in rows}
        fig, ax = plt.subplots(figsize=(7.2, 2.8))
        x = np.arange(3)
        w = 0.26
        shades = ["#2a78d6", "#6aa3e6", "#a9c9f0"]
        for i, (seed, vals) in enumerate(sorted(gains.items())):
            bars = ax.bar(x + (i - 1) * w, vals, w - 0.03, color=shades[i], label=f"seed {seed}")
            for rect, v in zip(bars, vals, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.15, f"+{v:.1f}", ha="center",
                        fontsize=7, color=INK2)
        ax.axhline(3, color=C["red"], lw=1.2, ls="--", label="pass bar: +3 points")
        ax.set_xticks(x, ["K = 1", "K = 3", "K = 5"])
        ax.set(ylabel="SSL minus scratch (points)", ylim=(0, 11),
               title="H1: what SSL pretraining adds to early accuracy (paired, per seed)")
        ax.legend(loc="upper right", ncols=4)
        return self._save(fig, "p3_ssl_gain")

    def p3_robustness(self) -> str:
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        rates = [0, 5, 10, 20]
        conds = ["clean", "drop_05", "drop_10", "drop_20"]
        for key in ("ssl", "scr", "dflt", "b5", "b2", "gru"):
            rs = self._eval(key, "robustness.json")
            m = np.array([[r["conditions"][c]["auc_k"] - r["conditions"]["clean"]["auc_k"]
                           for c in conds] for r in rs]).mean(0)
            ax.plot(rates, m, color=C[key], marker="o", ms=4, label=NAMES[key],
                    ls="--" if key in ("b2", "b5") else "-")
            label = NAMES[key] if key in ("b5", "b2", "gru") else (
                "the three PATs" if key == "ssl" else None)
            if label:
                ax.annotate(label, (20, m[-1]), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=INK2)
        ax.set_xticks(rates, ["0%", "5%", "10%", "20%"])
        ax.set(xlim=(0, 30), xlabel="share of packets dropped at test time",
               ylabel="change in AUC_K",
               title="Robustness: early accuracy lost when packets go missing")
        ax.legend(loc="lower left", fontsize=7)
        return self._save(fig, "p3_robustness")

    def p3_ablation(self) -> str:
        items = [("Ablation ref (4 ep)", "abl_ref4"), ("uniform loss ramp", "abl_ramp1"),
                 ("no augmentation", "abl_noaug"), ("no size side channel", "abl_noside"),
                 ("no label smoothing", "abl_ls0"), ("no dropout", "abl_drop0")]
        vals = [self._val_auc(f"ft-pat-{g}-d1open") for _, g in items]
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        y = np.arange(len(items))
        ax.barh(y, vals, color=[INK2] + [C["ssl"]] * (len(items) - 1), height=0.6)
        for yi, v in zip(y, vals, strict=True):
            ax.text(v + 0.0005, yi, f"{v:.3f}", va="center", fontsize=8, color=INK2)
        ax.set_yticks(y, [n for n, _ in items])
        ax.axvline(vals[0], color=INK2, lw=1, ls=":")
        ax.set(xlim=(min(vals) - 0.01, max(vals) + 0.005), xlabel="validation AUC_K (one seed)",
               title="Design ablations: one change at a time against the 4-epoch reference")
        ax.grid(axis="y", visible=False)
        return self._save(fig, "p3_ablation")

    def p3_labels(self) -> str:
        scr = [self._val_auc(f"ft-pat-scratch{s}-d1open") for s in ("_l01", "_l10", "")]
        ssl = [self._val_auc(f"ft-pat-ssl{s}-d1open") for s in ("_l01", "_l10", "")]
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        x = np.arange(3)
        ax.bar(x - 0.18, scr, 0.34, color=C["scr"], label="scratch")
        ax.bar(x + 0.18, ssl, 0.34, color=C["ssl"], label="SSL init")
        for xi, a, b in zip(x, scr, ssl, strict=True):
            ax.text(xi - 0.18, a + 0.002, f"{a:.3f}", ha="center", fontsize=7.5, color=INK2)
            ax.text(xi + 0.18, b + 0.002, f"{b:.3f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x, ["1% labels", "10% labels", "100% labels"])
        ax.set(ylim=(0.72, 0.82), ylabel="validation AUC_K",
               title="Fewer labels: SSL vs scratch, default recipe (one seed)")
        ax.legend(loc="upper left")
        return self._save(fig, "p3_labels")

    def p3_training(self) -> str:
        pt = _metrics(self.r / "kaggle-p3-s4/results/pt-pat_pretrain-npp_pfc-d1open-s0"
                      / "metrics.jsonl")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        st = sorted(pt["val_pfc_top1"])
        axes[0].plot([s + 1 for s in st], [pt["val_pfc_top1"][s] * 100 for s in st],
                     color=C["ssl"], marker="o", ms=3)
        axes[0].set(title="SSL pretraining: prefix-to-flow task", xlabel="epoch",
                    ylabel="val top-1 of the pretext task (%)")
        for key in ("ssl", "scr"):
            m = _metrics(self.r / "kaggle-p3-s3/results" / f"{GROUP[key]}-s0" / "metrics.jsonl")
            st = sorted(m["val_auc_k"])
            axes[1].plot([s + 1 for s in st], [m["val_auc_k"][s] for s in st], color=C[key],
                         marker="o", ms=3, label=NAMES[key])
        axes[1].set(title="Fine-tuning: validation AUC_K per epoch", xlabel="epoch",
                    ylabel="val AUC_K (seed 0)")
        axes[1].legend(loc="lower right", fontsize=7)
        return self._save(fig, "p3_training")

    def p3_reliability(self) -> str:
        r = self._eval("ssl", "report.json")[0]["reliability"]
        pts = [(c, a) for c, a in zip(r["bin_confidence"], r["bin_accuracy"], strict=True)
               if c is not None and a is not None]
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C["ssl"], marker="o", ms=4)
        ax.set(xlabel="model confidence", ylabel="actual accuracy", aspect="equal",
               title=f"Calibration at K=30 (ECE {r['ece']:.3f})")
        return self._save(fig, "p3_reliability")

    # ------------------------------------------------------------------ phase 4
    def p4_auroc(self) -> str:
        runs = self._p4("ssl")
        ks = [1, 2, 3, 5, 8, 12, 20, 30]
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        for sig, lab, col, ls in [("u", "combined score u (ours)", C["ssl"], "-"),
                                  ("energy_raw", "plain energy", C["scr"], "-"),
                                  ("mahal", "Mahalanobis term", C["gru"], "--"),
                                  ("surprise", "surprise term", C["b5"], "--")]:
            m = np.array([[r["h3"]["auroc"][sig][str(k)] for k in ks] for r in runs])
            ax.plot(ks, m.mean(0), ls, color=col, marker="o", ms=4, label=lab)
        ax.plot([6.5, 9.5], [0.85, 0.85], color=C["red"], lw=1.5, label="pass bar at K=8 (0.85)")
        ax.set(xlabel="packets seen (K)", ylabel="AUROC, known vs unknown", ylim=(0.4, 1.0),
               title="H3: how well each score separates unseen apps (SSL PAT, 3 seeds)")
        ax.legend(loc="lower right")
        return self._save(fig, "p4_auroc")

    def p4_pareto(self) -> str:
        run = self._p4("ssl")[0]
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        for pol, lab, col in [("safe_stop", "Safe-Stop (ours)", C["ssl"]),
                              ("p_echo", "P-ECHO", C["scr"]), ("p_rl", "P-RL", C["gru"]),
                              ("p_cape", "P-CAPE", C["b5"])]:
            f = _front(run["h2"]["closed_world"][pol]["front"])
            ax.plot(f[:, 0], f[:, 1] * 100, color=col, label=lab, lw=2)
        g = _jload(self.r / "phase4" / f"{GROUP['gru']}-s0" / "eval/phase4.json")
        f = _front(g["h2"]["closed_world"]["p_echo"]["front"])
        ax.plot(f[:, 0], f[:, 1] * 100, color=INK2, ls=":", lw=1.5, label="B3 GRU + P-ECHO")
        for b in (4, 6, 8):
            ax.axvline(b, color=GRID, lw=1, zorder=0)
        ax.set(xlim=(1, 12), ylim=(20, 95), xlabel="mean packets read per flow",
               ylabel="accuracy (%)",
               title="H2: accuracy vs packets read, each stopping rule (seed 0, closed world)")
        ax.legend(loc="lower right")
        return self._save(fig, "p4_pareto")

    def p4_budget(self) -> str:
        runs = self._p4("ssl")
        pols = [("safe_stop", "Safe-Stop"), ("p_echo", "P-ECHO"), ("p_rl", "P-RL"),
                ("p_cape", "P-CAPE")]
        cols = [C["ssl"], C["scr"], C["gru"], C["b5"]]
        fig, ax = plt.subplots(figsize=(7.2, 2.7))
        x = np.arange(3)
        w = 0.2
        for i, (pol, lab) in enumerate(pols):
            m = np.array([[r["h2"]["closed_world"][pol]["acc_at_budget"][b]
                           for b in ("4.0", "6.0", "8.0")] for r in runs]).mean(0) * 100
            bars = ax.bar(x + (i - 1.5) * w, m, w - 0.03, color=cols[i], label=lab)
            for rect, v in zip(bars, m, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center",
                        fontsize=6.5, color=INK2)
        ax.set_xticks(x, ["mean K = 4", "mean K = 6", "mean K = 8"])
        ax.set(ylim=(60, 96), ylabel="accuracy (%)",
               title="Accuracy at a fixed packet budget (SSL PAT, mean of 3 seeds)")
        ax.legend(loc="upper left", ncols=4)
        return self._save(fig, "p4_budget")

    def p4_controller(self) -> str:
        runs = self._p4("ssl")
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        x = np.arange(3)
        for i, (pol, col, lab) in enumerate([("controller", C["ssl"], "controller"),
                                             ("static", INK2, "static threshold")]):
            # mean_abs_error is already relative to the target
            m = np.array([[r["h4"]["budgets"][b][pol]["test_drift"]["mean_abs_error"]
                           for b in ("4.0", "6.0", "8.0")] for r in runs]).mean(0) * 100
            bars = ax.bar(x + (i - 0.5) * 0.36, m, 0.33, color=col, label=lab)
            for rect, v in zip(bars, m, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.15, f"{v:.1f}%",
                        ha="center", fontsize=7.5, color=INK2)
        ax.axhline(5, color=C["red"], lw=1, ls="--")
        ax.text(2.55, 5.2, "5% bar", color=C["red"], fontsize=8, ha="right")
        ax.set_xticks(x, ["target 4 packets", "target 6", "target 8"])
        ax.set(ylabel="budget tracking error (%)", ylim=(0, 8),
               title="H4: how close mean packets stays to the target over 18 drift weeks")
        ax.legend(loc="upper left")
        return self._save(fig, "p4_controller")

    # ------------------------------------------------------------------ phase 5
    def p5_decay(self) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True)
        for key in THREE_SEEDS:
            runs = self._p5(key, "drift.json")
            wk = [_week(w["period"]) for w in runs[0]["weeks"]]
            for ax, met in zip(axes, ["policy_accuracy", "policy_macro_f1"], strict=True):
                m = np.array([[w[met] for w in r["weeks"]] for r in runs]) * 100
                ax.plot(wk, m.mean(0), color=C[key], label=NAMES[key], marker="o", ms=2.5)
        for ax, t in zip(axes, ["accuracy under Safe-Stop (%)", "macro-F1 under Safe-Stop (%)"],
                         strict=True):
            ax.axvspan(31, 34.5, color="#f3f2ee", zorder=0)
            ax.set(title=t, xlabel="week of 2022")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle("Slow decay over 18 later weeks (mean of 3 seeds, mean K about 6)",
                     fontsize=10, fontweight="semibold")
        return self._save(fig, "p5_decay")

    def p5_early_late(self) -> str:
        runs = self._p5("ssl", "drift.json")
        wk = [_week(w["period"]) for w in runs[0]["weeks"]]
        fig, ax = plt.subplots(figsize=(7.2, 2.8))
        for met, lab, col in [("acc_k5", "after 5 packets", C["scr"]),
                              ("acc_k8", "after 8 packets", C["b5"]),
                              ("acc_k30", "after 30 packets", C["ssl"])]:
            m = np.array([[w[met] for w in r["weeks"]] for r in runs]) * 100
            ax.plot(wk, m.mean(0), color=col, label=lab, marker="o", ms=2.5)
        ax.axvspan(31, 34.5, color="#f3f2ee", zorder=0)
        ax.set(xlabel="week of 2022", ylabel="accuracy (%)",
               title="Do early decisions decay faster? No: the lines fall in parallel (SSL PAT)")
        ax.legend(loc="lower left", ncols=3)
        return self._save(fig, "p5_early_late")

    def p5_signals(self) -> str:
        runs = self._p5("ssl", "drift_monitor.json")
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        wk: list[int] = []
        for sig, lab, col in [("prior_kl", "class-prior KL (app-mix shift)", C["ssl"]),
                              ("mean_pkt_nll", "next-packet NLL (surprise)", C["scr"]),
                              ("reject_rate", "reject rate", C["gru"]),
                              ("mean_k", "mean K", C["b5"])]:
            zs = []
            for r in runs:
                st = r["static"]
                ref = st["reference"][sig]
                items = sorted(st["weekly"].items(), key=lambda kv: _week(kv[0]))
                wk = [_week(k) for k, _ in items]
                zs.append([(v[sig] - ref["mean"]) / ref["std"] for _, v in items])
            ax.plot(wk, np.mean(zs, 0), color=col, label=lab, marker="o", ms=2.5)
        ax.axvline(38, color=C["red"], lw=1, ls="--")
        ax.text(38.2, ax.get_ylim()[1] * 0.92,
                "class-prior KL alarms (wk 38);\nmacro-F1 is 3 points down (wk 37-38)",
                fontsize=7, color=C["red"], va="top")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set(xlabel="week of 2022", ylabel="distance from validation (std units)",
               title="Label-free drift signals, weekly mean (SSL PAT, static threshold, 3 seeds)")
        ax.legend(loc="upper left", fontsize=7)
        return self._save(fig, "p5_signals")

    def p5_spearman(self) -> str:
        labels = {"prior_kl": "class-prior KL", "mean_pkt_nll": "next-packet NLL",
                  "mean_safe_at_commit": "mean p_safe at commit", "commit_rate": "commit rate",
                  "reject_rate": "reject rate", "mean_k": "mean K"}
        runs = self._p5("ssl", "drift_monitor.json")
        vals = {s: float(np.mean([r["static"]["correlation"][s]["spearman_vs_policy_macro_f1"]
                                  for r in runs])) for s in labels}
        order = sorted(vals, key=lambda k: abs(vals[k]))
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        y = np.arange(len(order))
        ax.barh(y, [abs(vals[k]) for k in order], height=0.6,
                color=[C["ssl"] if abs(vals[k]) > 0.8 else "#a9c9f0" for k in order])
        for yi, k in zip(y, order, strict=True):
            ax.text(abs(vals[k]) + 0.01, yi, f"{vals[k]:+.2f}", va="center", fontsize=8,
                    color=INK2)
        ax.set_yticks(y, [labels[k] for k in order])
        ax.set(xlim=(0, 1.05), xlabel="|Spearman| with weekly macro-F1 (sign at bar end)",
               title="Which label-free signal follows the real accuracy loss? (SSL PAT, 22 weeks)")
        ax.grid(axis="y", visible=False)
        return self._save(fig, "p5_spearman")

    def p5_latency(self) -> str:
        eff = _jload(self.r / "phase5" / "efficiency.json")["models"]
        order = [("B2 CNN", "B2 CNN", C["b2"]), ("B3 GRU", "B3 GRU", C["gru"]),
                 ("PAT", next(k for k in eff if k.startswith("PAT")), C["ssl"])]
        full = [eff[k]["latency_batch1"]["median_ms"] for _, k, _ in order]
        step = [eff[k]["stream_step"]["median_ms"] for _, k, _ in order]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
        for ax, v, t, bar in [(axes[0], full, "full flow, batch 1 (ms)", 5.0),
                              (axes[1], step, "one streaming step (ms)", 1.0)]:
            ax.bar([o[0] for o in order], v, color=[o[2] for o in order], width=0.55)
            for i, vi in enumerate(v):
                ax.text(i, vi + 0.05, f"{vi:.2f}", ha="center", fontsize=8, color=INK2)
            ax.axhline(bar, color=C["red"], lw=1, ls="--")
            ax.text(-0.38, bar * 1.03, f"bar {bar:g} ms", color=C["red"], fontsize=7.5,
                    ha="left", va="bottom")
            ax.set(title=t, ylim=(0, max(max(v), bar) * 1.25))
        return self._save(fig, "p5_latency")

    def all(self) -> list[str]:
        names = [n for n in dir(self) if re.match(r"p\d_", n)]
        return [getattr(self, n)() for n in sorted(names)]


# ---------------------------------------------------------------------- file helpers
def _jload(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _metrics(path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out.setdefault(rec["key"], {})[rec["step"]] = rec["value"]
    return out


def _front(points: list[list[float]]) -> np.ndarray:
    f = np.asarray(points, dtype=float)
    return f[np.argsort(f[:, 0])]


def _week(period: str) -> int:
    m = re.search(r"(\d+)$", period)
    if m is None:
        raise ValueError(f"no week number in {period!r}")
    return int(m.group(1))


def _lead(cell: str) -> float:
    """First number of a cell such as ``+6.1 [+5.9, +6.2]``."""
    return float(cell.split()[0])


def _md_section(path: Path, heading: str) -> list[dict[str, str]]:
    """Rows of the first Markdown table under the heading that starts with ``heading``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(heading))
    rows: list[list[str]] = []
    for ln in lines[start + 1:]:
        if ln.startswith("## "):
            break
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif rows:
            break
    header, body = rows[0], rows[2:]
    return [dict(zip(header, r, strict=False)) for r in body]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/summaries/figures"))
    args = parser.parse_args(argv)
    _style()
    written = Figures(args.results, args.out).all()
    for name in written:
        print(f"wrote {args.out / name}")
    print(f"{len(written)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
