"""Toy prefill routing simulator on synthetic data.

Toy illustration only. Inspired by Li et al., "Minimizing Queueing Externality
for Prefill Routing in Disaggregated LLM Serving" (arXiv:2612.41966).
Every modelling choice here (instance count, cache size, token rate, prefix
groups, lengths) is the toy's own and is not taken from the paper.

Model:
- N prefill instances. Each is a FCFS server that computes uncached prompt
  tokens at a fixed rate (tokens per second). No batching, no decode stage.
- Each request belongs to one of G shared prefix groups (think system prompts).
  Its prompt is the group prefix plus a private suffix.
- Each instance keeps an LRU cache of whole prefix groups. A hit skips the
  prefix. A miss computes prefix plus suffix. The prefix counts as cached on
  the chosen instance from the moment the request is routed there.
- The backlog of an instance is the total uncached tokens not yet computed
  there. Under FCFS a request waits backlog / rate (queueing time), then runs
  for uncached / rate (execution time). TTFT here is the sum of the two.
- The router scores instance i as backlog_i + w * uncached_i and picks the
  minimum. With w = 1 this is the request's own prefill completion time.
  Small w leans toward load balance, large w leans toward cache affinity.
"""

import numpy as np


def make_groups(n_groups, seed, zipf_s=1.1):
    """Return (prefix_len, popularity) for the synthetic prefix groups.

    prefix_len[g] is the token length of group g's shared prefix.
    popularity[g] is the probability that a request uses group g (Zipf-like).
    """
    rng = np.random.default_rng(seed)
    prefix_len = rng.integers(2000, 8001, size=n_groups).astype(float)
    ranks = np.arange(1, n_groups + 1, dtype=float)
    popularity = ranks ** (-zipf_s)
    popularity /= popularity.sum()
    return prefix_len, popularity


def make_arrivals(rate, n_req, popularity, seed):
    """Return a dict with Poisson arrival times, group ids and suffix lengths."""
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.exponential(1.0 / rate, size=n_req))
    groups = rng.choice(len(popularity), size=n_req, p=popularity)
    suffix = rng.integers(500, 3001, size=n_req).astype(float)
    return {"t": times, "g": groups, "s": suffix}


def simulate(arrivals, prefix_len, w, n_inst=4, cache_cap=6,
             tok_rate=20000.0, warmup=500):
    """Route one synthetic request stream with static weight w.

    Returns a dict of summary metrics computed after the first `warmup`
    requests: mean and P90 TTFT (seconds), queueing share of total TTFT,
    and cache hit rate.
    """
    times, groups, suffix = arrivals["t"], arrivals["g"], arrivals["s"]
    n = len(times)
    backlog = np.zeros(n_inst)          # uncached tokens left per instance
    caches = [[] for _ in range(n_inst)]  # LRU lists, most recent at the end
    last = 0.0
    queue_t = np.empty(n)
    exec_t = np.empty(n)
    hit = np.zeros(n, dtype=bool)

    for k in range(n):
        now = times[k]
        # Fluid FCFS: every busy instance drains tok_rate tokens per second.
        backlog = np.maximum(0.0, backlog - tok_rate * (now - last))
        last = now
        g = groups[k]
        uncached = np.array([
            suffix[k] + (0.0 if g in caches[i] else prefix_len[g])
            for i in range(n_inst)
        ])
        score = backlog + w * uncached
        i = int(np.argmin(score))       # ties go to the lowest index

        queue_t[k] = backlog[i] / tok_rate
        exec_t[k] = uncached[i] / tok_rate
        hit[k] = uncached[i] == suffix[k]
        backlog[i] += uncached[i]       # this request now delays later ones

        lru = caches[i]
        if g in lru:
            lru.remove(g)
        lru.append(g)
        if len(lru) > cache_cap:
            lru.pop(0)

    q = queue_t[warmup:]
    e = exec_t[warmup:]
    ttft = q + e
    return {
        "mean_ttft": float(ttft.mean()),
        "p90_ttft": float(np.percentile(ttft, 90)),
        "queue_share": float(q.sum() / ttft.sum()),
        "hit_rate": float(hit[warmup:].mean()),
    }
