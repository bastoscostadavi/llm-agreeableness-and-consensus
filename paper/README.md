# From LLM Agreeableness to Multi-Agent Consensus

[Working draft](main.pdf) · [Source](main.tex) · [Analysis and reproduction](../phase_fit/README.md)

The seven main sections occupy eight pages. References begin on page nine. Figure 1 places both nine-round fits on the order-parameter map, next to simulated opinion and trust profiles. Figure 2 shows sample prompts and Figure 3 tests Luna forecasts. Appendix E covers Haiku sensitivity and the forecast to round 57. Appendix F compares three measures of collective order.

To build from the repository root with LaTeX, BibTeX and latexmk, run

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The ICML 2027 style files and all three plots ([phase.pdf](../phase_fit/results/phase.pdf), [forecast.pdf](../phase_fit/results/forecast.pdf) and [orders.pdf](../phase_fit/results/orders.pdf)) are included. Building the manuscript requires no simulations.

The Luna and Haiku round-three and round-six forecasts are retrospective. The [Haiku round-57 forecasts](../haiku/RESULTS.md) were saved without consulting extension responses. Future replications should save forecasts before collecting later responses, keep the tie convention explicit and report both endpoint definitions.
