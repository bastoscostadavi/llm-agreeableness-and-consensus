# Numerical checks

These are deterministic synthetic data. None of these responses came from an LLM or entered the Luna fits.

The recovery run uses a known shift of 0.6 and four independent initializations, with three agents, six spherical issues, three dimensions and 48 exchanges per society. To rerun from the project root, use a fresh output directory or keep the existing transcripts to verify and resume them.

```sh
python3 -m consensus.run validation/recovery --backend synthetic --a .6 \
    --runs 4 --geometry sphere --p 6 --steps 48
python3 -m consensus.fit --train validation/recovery/1 validation/recovery/2 \
    --test validation/recovery/3 validation/recovery/4 --out validation/recovery/results
python3 -m consensus.phase --out validation/phase_smoke.csv --replicates 5 --steps 40 --batch-size 2
python3 -m pytest -q
```

The fitted parameter should be 0.6 with negligible prediction error. The small phase scan exercises batch splitting. It is not used to estimate consensus rates in the pilot. Tests also cover null and negative recovery, held-out separation, direct numerical integration of the original posterior, covariance and direction checks, and transcript validation. Synthetic recovery checks consistency of the code. It cannot establish that the reporting model describes an LLM.
