# A Static Weight Sweep for a Toy Prefill Router

A small simulator of cache-aware prefill routing that sweeps one static weight on uncached tokens at three loads and reports how P90 TTFT and the queueing share of TTFT respond.

Inspired by Li et al., Minimizing Queueing Externality for Prefill Routing in Disaggregated LLM Serving (arXiv:2612.41966). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/toy-prefill-routing-sweep-1966/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Requests per run | 6000 |
| Prefill instances | 4 |
| Best weight, low load (16 req/s) | 1.0 |
| P90 TTFT at best weight, low load (s) | 0.342 |
| P90 TTFT at w = 1, low load (s) | 0.342 |
| Best weight, mid load (24 req/s) | 2.0 |
| P90 TTFT at best weight, mid load (s) | 0.421 |
| P90 TTFT at w = 1, mid load (s) | 0.501 |
| Best weight, high load (32 req/s) | 4.0 |
| P90 TTFT at best weight, high load (s) | 1.39 |
| P90 TTFT at w = 1, high load (s) | 16.34 |
| Share of TTFT spent queueing, w = 1, high load | 0.983 |

- In this toy run at 16 requests per second, the lowest P90 TTFT came at w = 1 (0.342 s). Larger weights raised the cache hit rate to 92.0% but P90 rose slightly to 0.377 s.
- At 24 requests per second, the lowest P90 came at w = 2 (0.421 s, compared with 0.501 s at w = 1). Small weights did badly here, with P90 reaching 47.548 s at w = 0.125.
- At 32 requests per second, w = 1 gave a P90 of 16.34 s, and 98.3% of TTFT was spent queueing. The best weight, w = 4, gave a P90 of 1.39 s.
- Across the three loads in this synthetic setup, the best weight moved upward as load rose (1, then 2, then 4). Very large weights still raised the hit rate but hurt P90 at high load, reaching 2.721 s at w = 16.

## Limits

- Everything runs on synthetic requests the code generates (32 prefix groups, Zipf popularity, 4 FCFS instances with small LRU caches). The best weights are a property of this toy setup, not of any real system.
- Each load uses a single arrival stream, so the results carry no error bars and could shift with a different random stream.
- This is not the paper's data or system, and it is not a test of the paper's method or numbers. It only illustrates the idea in a small simulation.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
