"""Static weight sweep for a toy prefill router (synthetic data only).

Toy illustration. Inspired by Li et al., "Minimizing Queueing Externality
for Prefill Routing in Disaggregated LLM Serving" (arXiv:2612.41966).

The router scores each instance as backlog + w * uncached tokens. This script
sweeps the fixed weight w at three arrival rates and records P90 TTFT, mean
TTFT, queueing share of TTFT and cache hit rate. Every weight sees the same
synthetic arrival stream at a given load (common random numbers).

Run from the repo root:  python3 src/run_demo.py
Outputs: results/results.json and results/figure.png
"""

import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import make_groups, make_arrivals, simulate  # noqa: E402

# Toy settings. All of these are choices of this demo.
LOADS = {"low": 16.0, "mid": 24.0, "high": 32.0}   # requests per second
WEIGHTS = [2.0 ** k for k in range(-3, 5)]          # 1/8 ... 16
N_REQ = 6000
WARMUP = 500
N_INST = 4
CACHE_CAP = 6
N_GROUPS = 32
TOK_RATE = 20000.0                                  # tokens per second

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results")


def run_sweep():
    """Return {load_name: [metrics dict per weight]}."""
    prefix_len, popularity = make_groups(N_GROUPS, seed=7)
    table = {}
    for li, (name, rate) in enumerate(LOADS.items()):
        arrivals = make_arrivals(rate, N_REQ, popularity, seed=100 + li)
        table[name] = [
            simulate(arrivals, prefix_len, w, n_inst=N_INST,
                     cache_cap=CACHE_CAP, tok_rate=TOK_RATE, warmup=WARMUP)
            for w in WEIGHTS
        ]
    return table


def summarize(table):
    """Build the flat results dict (at most 12 keys)."""
    i1 = WEIGHTS.index(1.0)
    res = {"n_requests": N_REQ, "n_instances": N_INST}
    for name in LOADS:
        p90 = [r["p90_ttft"] for r in table[name]]
        b = int(np.argmin(p90))
        res[f"best_w_{name}"] = WEIGHTS[b]
        res[f"p90_best_{name}"] = round(p90[b], 3)
        res[f"p90_w1_{name}"] = round(p90[i1], 3)
    res["qshare_w1_high"] = round(table["high"][i1]["queue_share"], 3)
    return res


def plot(table, path):
    """Two panels: P90 TTFT vs w, and queueing share of TTFT vs w."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)
    styles = [("-", "o"), ("--", "s"), (":", "^")]
    for (name, rate), (ls, mk) in zip(LOADS.items(), styles):
        rows = table[name]
        p90 = [r["p90_ttft"] for r in rows]
        qs = [100.0 * r["queue_share"] for r in rows]
        label = f"{name} load ({rate:g} req/s)"
        axes[0].plot(WEIGHTS, p90, color="black", linestyle=ls, marker=mk,
                     markerfacecolor="white", label=label)
        b = int(np.argmin(p90))
        axes[0].plot([WEIGHTS[b]], [p90[b]], color="black", marker=mk,
                     markersize=9, linestyle="none")
        axes[1].plot(WEIGHTS, qs, color="black", linestyle=ls, marker=mk,
                     markerfacecolor="white", label=label)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.axvline(1.0, color="gray", linewidth=0.8)
        ax.set_xlabel("static weight w on uncached tokens")
        ax.grid(True, color="0.85", linewidth=0.5)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("P90 TTFT (s), filled marker = lowest")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("queueing share of total TTFT (%)")
    axes[1].set_ylim(0, 100)
    fig.suptitle("Toy prefill router, static weight sweep (synthetic data)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    table = run_sweep()
    res = summarize(table)

    print("Toy prefill routing sweep on synthetic data")
    print(f"{N_INST} instances, cache {CACHE_CAP} groups each, "
          f"{N_REQ} requests per run, first {WARMUP} dropped")
    for name, rate in LOADS.items():
        print(f"\n{name} load, {rate:g} req/s")
        print("     w   p90(s)  mean(s)  queue%   hit%")
        for w, r in zip(WEIGHTS, table[name]):
            print(f"{w:6.3f} {r['p90_ttft']:8.3f} {r['mean_ttft']:8.3f} "
                  f"{100 * r['queue_share']:7.1f} {100 * r['hit_rate']:6.1f}")
        print(f"lowest P90 at w = {res['best_w_' + name]:g}")

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    plot(table, os.path.join(OUT_DIR, "figure.png"))
    print(f"\nWrote results/results.json and results/figure.png "
          f"in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
