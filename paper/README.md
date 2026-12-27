# From LLM Agreeableness to Multi-Agent Consensus

[Working draft](main.pdf) · [Source](main.tex) · [Analysis and reproduction](../phase_fit/README.md)

The introduction points to Figure 1, which pairs the 12-agent phase map with simulated opinion and trust vectors from two 48-agent societies. A separate [placement plot](../phase_fit/results/placement.pdf) shows the nine-round Luna fit and its 95% credible region. Figure 2 tests predictions made using only the first three or six rounds. Appendix C documents the sensitivity to 50% answers.

To build from the repository root with LaTeX, BibTeX and latexmk, run

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The ICML 2027 style files and both vector figures ([phase.pdf](../phase_fit/results/phase.pdf) and [forecast.pdf](../phase_fit/results/forecast.pdf)) are included. Building the manuscript requires no simulation runs.

This anonymous working draft covers one model population. Before extending the tables to more models, save each population's forecasts at rounds three and six, keep the tie rule explicit and report both endpoint definitions. The current Luna backtest was designed after the outcomes were known.
