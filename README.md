# Cheaper Blind Rotation for FHE Bootstrapping

ThIS repository contains an implementation of blind
rotation algorithm compared in our research, all of them built on the same ring
arithmetic, the same gadget decomposition and the same key generation, so that
the provided times and operation counts are directly comparable:

The `girih/blindrot/classic.py` contains AP ([CRYPTO 2014](https://doi.org/10.1007/978-3-662-44371-2_17) / [EUROCRYPT 2015](https://doi.org/10.1007/978-3-662-46800-5_24)), GINX for binary keys ([EUROCRYPT 2016](https://doi.org/10.1007/978-3-662-49896-5_19) / [ASIACRYPT 2016](https://doi.org/10.1007/978-3-662-53887-6_1)), GINX with combined keys for ternary keys, and GINX for Gaussian keys. The `girih/blindrot/auto.py` consists of windowed Horner ([EUROCRYPT 2023](https://doi.org/10.1007/978-3-031-30620-4_8)), merged traversal ([ASIACRYPT 2025](https://doi.org/10.1007/978-981-95-5122-4_1)), signed evaluation keys ([EUROCRYPT 2024](https://doi.org/10.1007/978-3-031-58723-8_12) / [TCHES 2024](https://doi.org/10.46586/tches.v2024.i3.418-451)), and shortcut set `S_K` ([ASIACRYPT 2025](https://doi.org/10.1007/978-981-95-5122-4_1)). The `girih/blindrot/girih.py` is our Girih technique.

It also contains the exact average case analysis of our research
(`girih/analysis.py`), the noise and failure probability model
(`girih/noise.py`), the symbolic operation counts (`girih/complexity.py`) and
the mask fitting optimizer (`girih/maskfit.py`).

## Producing results 
```bash
python3 scripts/run_correctness.py
```
This generates fresh keys, runs blind rotation on random inputs, decrypts
the accumulator and compares it against the value computed in the clear. It
prints the maximum deviation of each method and exits with a non-zero status if
any of them exceeds the decryption radius `Q/8`.

The four scripts below regenerate our findings. Results are
written to `results/` as CSV and to `figures/` as EPS.
```bash
python3 scripts/run_correctness.py          # correctness of our implementations
python3 scripts/run_counts.py 600           # exact vs measured counts
python3 scripts/run_benchmark.py 4          # key sizes, transforms, wall-clock time
python3 scripts/run_gate.py 5               # full gate bootstrapping
python3 scripts/make_figures.py             # plot the results
```

Total runtime is about twenty minutes on one core. The argument of
`run_counts.py` and `run_benchmark.py` is the number of Monte Carlo samples and
of timing repetitions respectively; the defaults reproduce our research outputs.

## Notes on the implementation

Transforms are batched over the `2*dg` decomposition polynomials of an external
product. The modulus `Q = 268369921` is the largest prime below `2^28` with
`4096 | Q-1`, so the same modulus serves both `N = 1024` and `N = 2048`. The key sizes provided by the scripts are the full sizes,
computed from the formulas in `girih/complexity.py`. The `girih/ops.py` counts external products, key switches and
transforms. The transform counter is reset after key generation so that the
provided counts refer to one blind rotation only.

The `maskfit` ranks candidate moves by cost effectiveness using a
constant time local gap update, verifies the best ten exactly, and applies the
winner. It also compares the greedy solution against the single most profitable
move, which is what gives the approximation guarantee. The
budget is a fixed constant of the parameter set, so the bound on the added
modulus switching error holds uniformly over ciphertexts. The `girih/params.py` defines the four sets used in our research. To evaluate a new
one, add a `Params` instance and pass it to the scripts. The two points that
matter for Girih are the shortcut radius `K`, which fixes the key size at
`(2K+3)n` gadget ciphertexts, and the noise budget `rho`, which fixes the added
modulus switching error. `girih.noise.max_sum_e2` returns the largest budget
compatible with a target failure probability, and `girih.analysis` predicts the
resulting key switch count.

