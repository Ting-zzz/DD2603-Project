#!/usr/bin/env python3
"""Preview plots for the three held-out synthetic test suites.

From project/:

  python student/plot_heldout_tests.py

Reads student/*_test/results/*/trials.csv and writes PNGs under
student/heldout_plots/. Obstacle suite is labelled "With obstacle".
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# This file lives in student/; project/ is one level up (same as compute_theta.py).
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "heldout_plots"
PROJECT = ROOT

SUITES = [
    (
        "fixed_container_test",
        "Fixed container (held-out starts)",
        "student/fixed_container_test/results/fixed_container_test",
    ),
    (
        "insertion_container_test",
        "Moving container (held-out starts)",
        "student/insertion_container_test/results/insertion_container_test",
    ),
    (
        "insertion_container_with_obstacle_test",
        "With obstacle (held-out starts)",
        "student/insertion_container_with_obstacle_test/results/insertion_container_with_obstacle_test",
    ),
]
OVERVIEW_TITLES = {
    "fixed_container_test": "Fixed container",
    "insertion_container_test": "Moving container",
    "insertion_container_with_obstacle_test": "With obstacle",
}
ANGLES = [30, 90, 120, 150]
BIN_EDGES = [0, 90, 120, 150, 181]
BIN_NAMES = ["[0,90)", "[90,120)", "[120,150)", "[150,180]"]
POLICIES = ["RFMP", "EFMP"]
COLORS = {"RFMP": "#d62728", "EFMP": "#1f77b4"}


def load_trials(rel: str) -> list[dict]:
    csv_path = PROJECT / rel / "trials.csv"
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            row["theta_deg"] = int(float(row["theta_deg"]))
            row["start_id"] = int(row["start_id"])
            for k in ("success", "rod_inside", "rod_free_at_end", "safety_stop"):
                row[k] = int(float(row[k])) if row[k] != "" else 0
            for k in (
                "position_error_m",
                "theta_e_deg",
                "insertion_depth_m",
                "obstacle_displacement_m",
            ):
                if k in row and row[k] not in ("", None):
                    row[k] = float(row[k])
                elif k in row:
                    row[k] = float("nan")
            rows.append(row)
    return rows


def group_success(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["policy"], r["theta_deg"], r["start_id"])].append(r["success"])
    per_start = defaultdict(list)
    for (pol, th, _sid), vals in by.items():
        per_start[(pol, th)].append(float(np.mean(vals)))
    out = {}
    for pol in POLICIES:
        for th in ANGLES:
            xs = per_start.get((pol, th), [])
            out[(pol, th)] = {
                "mean": float(np.mean(xs)) if xs else float("nan"),
                "n_trials": sum(1 for r in rows if r["policy"] == pol and r["theta_deg"] == th),
                "n_ok": sum(r["success"] for r in rows if r["policy"] == pol and r["theta_deg"] == th),
            }
    return out


def failure_modes(rows: list[dict]):
    counts = defaultdict(lambda: defaultdict(int))
    n = defaultdict(lambda: defaultdict(int))
    for r in rows:
        pol, th = r["policy"], r["theta_deg"]
        n[pol][th] += 1
        if r["success"]:
            key = "success"
        elif r["safety_stop"]:
            key = "safety_stop"
        elif r["rod_inside"] and not r["rod_free_at_end"]:
            key = "inside_held"
        else:
            key = "miss"
        counts[pol][th, key] += 1
    return counts, n


def endpoint_stats(rows: list[dict], field: str) -> dict:
    by = defaultdict(list)
    for r in rows:
        v = r.get(field)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        by[(r["policy"], r["theta_deg"], r["start_id"])].append(v)
    per_start = defaultdict(list)
    n_meas = defaultdict(int)
    for (pol, th, _sid), vals in by.items():
        per_start[(pol, th)].append(float(np.mean(vals)))
        n_meas[(pol, th)] += len(vals)
    out = {}
    for pol in POLICIES:
        for th in ANGLES:
            xs = per_start.get((pol, th), [])
            out[(pol, th)] = {
                "mean": float(np.mean(xs)) if xs else float("nan"),
                "n": n_meas.get((pol, th), 0),
            }
    return out


def bin_index(theta: float) -> int:
    i = int(np.searchsorted(BIN_EDGES, theta, side="right") - 1)
    return min(max(i, 0), len(BIN_NAMES) - 1)


def per_start_rows(rows: list[dict]) -> list[dict]:
    """One row per (policy, start): success rate and mean θe over repeats."""
    bucket = defaultdict(list)
    for r in rows:
        bucket[(r["policy"], r["start_id"])].append(r)
    out = []
    for (pol, sid), trials in sorted(bucket.items()):
        te = [t["theta_e_deg"] for t in trials if isinstance(t.get("theta_e_deg"), float) and not math.isnan(t["theta_e_deg"])]
        pe = [t["position_error_m"] for t in trials if isinstance(t.get("position_error_m"), float) and not math.isnan(t["position_error_m"])]
        theta = trials[0]["theta_deg"]
        out.append(
            {
                "policy": pol,
                "start_id": sid,
                "theta_deg": theta,
                "bin_id": bin_index(theta),
                "success": float(np.mean([t["success"] for t in trials])),
                "theta_e": float(np.mean(te)) if te else float("nan"),
                "pos_err": float(np.mean(pe)) if pe else float("nan"),
            }
        )
    return out


def jitter_theta(starts: list[dict]) -> dict[int, float]:
    """Spread the five starts at the same designed angle so scatter points do not overlap."""
    by_th = defaultdict(list)
    for r in starts:
        if r["policy"] == POLICIES[0]:
            by_th[r["theta_deg"]].append(r["start_id"])
    shift = {}
    for th, sids in by_th.items():
        sids = sorted(sids)
        for i, sid in enumerate(sids):
            shift[sid] = th + (i - (len(sids) - 1) / 2) * 1.8
    return shift


def plot_eval_style(starts: list[dict], folder: Path, title: str) -> None:
    """Match compute_theta.py: per-start scatter + θ bins (same bins as the paper)."""
    shift = jitter_theta(starts)
    rfmp = [r for r in starts if r["policy"] == "RFMP"]
    efmp = [r for r in starts if r["policy"] == "EFMP"]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar([r["start_id"] for r in rfmp], [r["theta_deg"] for r in rfmp], color="0.45")
    ax.set_xlabel("Start ID")
    ax.set_ylabel(r"Start $\theta$ (deg)")
    ax.set_title(title + r" — $\theta$ of each held-out start")
    for edge in BIN_EDGES[1:-1]:
        ax.axhline(edge, color="0.7", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(folder / "theta_per_demo.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for rows, lab in ((rfmp, "RFMP"), (efmp, "EFMP")):
        xs = [shift[r["start_id"]] for r in rows]
        ys = [r["success"] for r in rows]
        ax.scatter(xs, ys, s=36, color=COLORS[lab], label=lab, zorder=3)
    ax.set_xlabel(r"$\theta$ (deg)")
    ax.set_ylabel("Success rate (inside and released)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(0, 180)
    ax.legend(frameon=False)
    ax.set_title("Per-start success vs θ")
    for edge in BIN_EDGES[1:-1]:
        ax.axvline(edge, color="0.85", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(folder / "success_vs_theta.png", dpi=160)
    plt.close(fig)

    def binned(subset, key):
        means, ns = [], []
        for b in range(len(BIN_NAMES)):
            vals = [r[key] for r in subset if r["bin_id"] == b and not math.isnan(r[key])]
            means.append(float(np.mean(vals)) if vals else np.nan)
            ns.append(len(vals))
        return means, ns

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    xx = np.arange(len(BIN_NAMES))
    width = 0.36
    for i, (lab, subset) in enumerate((("RFMP", rfmp), ("EFMP", efmp))):
        means, ns = binned(subset, "success")
        offs = xx + (-width / 2 if i == 0 else width / 2)
        ax.bar(offs, means, width, color=COLORS[lab], label=lab)
        for xi, m, n in zip(offs, means, ns):
            if np.isfinite(m):
                ax.text(xi, min(m + 0.03, 1.12), f"n={n}", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels(BIN_NAMES)
    ax.set_ylabel("Mean success rate")
    ax.set_ylim(0, 1.25)
    ax.legend(frameon=False)
    ax.set_title("Success vs θ bins")
    fig.tight_layout()
    fig.savefig(folder / "success_vs_theta_bins.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for rows, lab in ((rfmp, "RFMP"), (efmp, "EFMP")):
        keep = [r for r in rows if not math.isnan(r["theta_e"])]
        ax.scatter(
            [shift[r["start_id"]] for r in keep],
            [r["theta_e"] for r in keep],
            s=36,
            color=COLORS[lab],
            label=lab,
            zorder=3,
        )
    ax.set_xlabel(r"Required rotation $\theta$ (deg)")
    ax.set_ylabel(r"Final orientation error $\theta_e$ (deg)")
    ax.set_xlim(0, 180)
    ax.legend(frameon=False)
    ax.set_title(r"Per-start mean $\theta_e$ vs $\theta$")
    for edge in BIN_EDGES[1:-1]:
        ax.axvline(edge, color="0.85", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(folder / "theta_e_vs_theta.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, (lab, subset) in enumerate((("RFMP", rfmp), ("EFMP", efmp))):
        means, ns = binned(subset, "theta_e")
        offs = xx + (-width / 2 if i == 0 else width / 2)
        ax.bar(offs, [0 if math.isnan(m) else m for m in means], width, color=COLORS[lab], label=lab)
        for xi, m, n in zip(offs, means, ns):
            if np.isfinite(m):
                ax.text(xi, m + 1.0, f"n={n}", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels(BIN_NAMES)
    ax.set_ylabel(r"Mean $\theta_e$ (deg)")
    ax.legend(frameon=False)
    ax.set_title(r"Orientation error vs $\theta$ bins")
    fig.tight_layout()
    fig.savefig(folder / "theta_e_vs_theta_bins.png", dpi=160)
    plt.close(fig)


def start_rates(rows: list[dict]):
    by = defaultdict(list)
    meta = {}
    for r in rows:
        by[(r["policy"], r["start_id"])].append(r["success"])
        meta[r["start_id"]] = r["theta_deg"]
    rates = {pol: {} for pol in POLICIES}
    for (pol, sid), vals in by.items():
        rates[pol][sid] = float(np.mean(vals))
    return rates, meta


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    all_succ = {}
    x = np.arange(len(ANGLES))
    w = 0.36
    OUT.mkdir(parents=True, exist_ok=True)

    for slug, title, rel in SUITES:
        rows = load_trials(rel)
        folder = OUT / slug
        folder.mkdir(exist_ok=True)
        succ = group_success(rows)
        all_succ[slug] = succ
        modes, ntab = failure_modes(rows)
        te = endpoint_stats(rows, "theta_e_deg")
        pe = endpoint_stats(rows, "position_error_m")
        rates, meta = start_rates(rows)

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for pol in POLICIES:
            means = [succ[(pol, th)]["mean"] for th in ANGLES]
            offs = x + (-w / 2 if pol == "RFMP" else w / 2)
            ax.bar(offs, means, w, color=COLORS[pol], label=pol)
            for xi, m, st in zip(offs, means, [succ[(pol, th)] for th in ANGLES]):
                ax.text(xi, min(m + 0.04, 1.08), f"{st['n_ok']}/{st['n_trials']}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a}°" for a in ANGLES])
        ax.set_ylim(0, 1.22)
        ax.set_ylabel("Completion rate")
        ax.set_xlabel(r"Start geodesic $\theta$ (to reference)")
        ax.set_title(title + "\n5 starts × 7 repeats = 35 trials per angle")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "01_success_by_angle.png", dpi=170)
        plt.close(fig)

        keys = ["success", "inside_held", "miss", "safety_stop"]
        labels = ["Completed", "Inside, still held", "Tip not inside", "Safety stop"]
        pal = ["#2ca02c", "#ff7f0e", "#7f7f7f", "#9467bd"]
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
        for ax, pol in zip(axes, POLICIES):
            bottoms = np.zeros(len(ANGLES))
            for key, lab, col in zip(keys, labels, pal):
                h = [modes[pol][th, key] / max(ntab[pol][th], 1) for th in ANGLES]
                ax.bar(x, h, 0.7, bottom=bottoms, color=col, label=lab)
                bottoms += np.array(h)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{a}°" for a in ANGLES])
            ax.set_title(pol)
            ax.set_ylim(0, 1.05)
        axes[0].set_ylabel("Fraction of 35 trials")
        axes[1].legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle(title + " — failure modes", y=1.02)
        fig.tight_layout()
        fig.savefig(folder / "02_failure_modes.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for pol in POLICIES:
            means = [te[(pol, th)]["mean"] for th in ANGLES]
            offs = x + (-w / 2 if pol == "RFMP" else w / 2)
            ax.bar(offs, [0 if math.isnan(m) else m for m in means], w, color=COLORS[pol], label=pol)
            for xi, st in zip(offs, [te[(pol, th)] for th in ANGLES]):
                if st["n"] == 0:
                    ax.text(xi, 2, "n=0", ha="center", fontsize=7, rotation=90)
                elif not math.isnan(st["mean"]):
                    ax.text(xi, st["mean"] + 1.5, f"n={st['n']}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a}°" for a in ANGLES])
        ax.set_ylabel(r"Final orientation error $\theta_e$ (deg)")
        ax.set_xlabel(r"Start $\theta$")
        ax.set_title(title + r" — $\theta_e$ (mean across starts)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "03_theta_e_by_angle.png", dpi=170)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for pol in POLICIES:
            means = [
                pe[(pol, th)]["mean"] * 100 if not math.isnan(pe[(pol, th)]["mean"]) else 0
                for th in ANGLES
            ]
            offs = x + (-w / 2 if pol == "RFMP" else w / 2)
            ax.bar(offs, means, w, color=COLORS[pol], label=pol)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a}°" for a in ANGLES])
        ax.set_ylabel("Final position error (cm)")
        ax.set_xlabel(r"Start $\theta$")
        ax.set_title(title + " — wrist-to-reference position error")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "04_position_error_by_angle.png", dpi=170)
        plt.close(fig)

        sids = sorted(meta)
        fig, ax = plt.subplots(figsize=(8.8, 3.4))
        xx = np.arange(len(sids))
        for pol in POLICIES:
            ys = [rates[pol].get(sid, 0) for sid in sids]
            ax.bar(xx + (-0.18 if pol == "RFMP" else 0.18), ys, 0.36, color=COLORS[pol], label=pol)
        ax.set_xticks(xx)
        ax.set_xticklabels([f"{sid}\n{meta[sid]}°" for sid in sids], fontsize=7)
        ax.set_ylabel("Success (7 repeats)")
        ax.set_xlabel("start_id  /  θ")
        ax.set_ylim(0, 1.15)
        ax.set_title(title + " — per-start success")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(folder / "05_success_by_start.png", dpi=170)
        plt.close(fig)

        if slug.endswith("obstacle_test"):
            od = endpoint_stats(rows, "obstacle_displacement_m")
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            for pol in POLICIES:
                means = [
                    od[(pol, th)]["mean"] * 100 if not math.isnan(od[(pol, th)]["mean"]) else 0
                    for th in ANGLES
                ]
                offs = x + (-w / 2 if pol == "RFMP" else w / 2)
                ax.bar(offs, means, w, color=COLORS[pol], label=pol)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{a}°" for a in ANGLES])
            ax.set_ylabel("Obstacle centre displacement (cm)")
            ax.set_title(title + " — obstacle movement (not proof of contact)")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(folder / "06_obstacle_displacement.png", dpi=170)
            plt.close(fig)

        plot_eval_style(per_start_rows(rows), folder, title)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), sharey=True)
    for ax, (slug, _, _) in zip(axes, SUITES):
        succ = all_succ[slug]
        for pol in POLICIES:
            means = [succ[(pol, th)]["mean"] for th in ANGLES]
            offs = x + (-w / 2 if pol == "RFMP" else w / 2)
            ax.bar(offs, means, w, color=COLORS[pol], label=pol)
            for xi, st in zip(offs, [succ[(pol, th)] for th in ANGLES]):
                ax.text(
                    xi,
                    min(st["mean"] + 0.035, 1.08),
                    f"{st['n_ok']}/{st['n_trials']}",
                    ha="center",
                    fontsize=6.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a}°" for a in ANGLES])
        ax.set_title(OVERVIEW_TITLES[slug], fontsize=10)
        ax.set_ylim(0, 1.22)
    axes[0].set_ylabel("Completion rate")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(r"Held-out starts — completion vs start $\theta$  (35 trials per bar)", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "00_overview_success_by_angle.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figures in {OUT}")


if __name__ == "__main__":
    main()
