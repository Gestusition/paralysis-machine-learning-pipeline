# Article Manuscript (`Tomris-Hybrid`)

LaTeX source, BibTeX bibliography, and reproducible vector figures for:

> **A Novel Hybrid Intracortical Speech Decoding Model for Drift-Resilient Brain-Computer Interfaces**  
> Kıraç Polatkan  
> Department of Computer Engineering, Istanbul Arel University  
> Repository: <https://github.com/Gestusition/paralysis-machine-learning-pipeline>

## Files

- `main.tex`: Main Springer-style single-column LaTeX manuscript (compatible with Overleaf `pdfLaTeX`, `XeLaTeX`, and `Tectonic`).
- `references.bib`: Peer-reviewed BCI and machine learning bibliography, including primary BrainGate T15 dataset citations (`10.5061/dryad.2280gb64f` and `10.1038/s41586-025-09127-3`).
- `figures/`: Vector PDF and 300-DPI PNG figures generated directly from verified `reporting.py` and frozen evaluation outputs (`fig1_error_evolution`, `fig2_error_clusters`, `fig3_per_by_model`, `fig4_per_by_day`). Figure 3 (the Tomris-Hybrid workflow and interchangeable task-head diagram) is rendered natively via TikZ inside `main.tex`.
- `generate_figures.py`: Reproducible figure generator reading `artifacts/report/report.json` and the frozen `metrics.json` ledgers.
- `main.pdf`: Compiled PDF manuscript.

## Reproducing Tables, Figures, and PDF

1. Recompute the verified comparison tables and bootstrap confidence intervals from frozen test outputs:
   ```sh
   uv run --frozen --extra reporting python -m paralysis_pipeline.reporting \
     --predictions "GRU (width 96)=artifacts/voice-2026-primary-final/gru-s0-lr0.001/predictions.jsonl" \
     --predictions "GRU (width 112)=artifacts/voice-2026-fusion-final/gru112-s0-lr0.001/predictions.jsonl" \
     --predictions "Tomris-Fusion=artifacts/voice-2026-fusion-final/tomris-fusion-s0-lr0.003/predictions.jsonl" \
     --predictions "Tomris-Preview=artifacts/voice-2026-primary-final/tomris-preview-s0-lr0.003/predictions.jsonl" \
     --out artifacts/report
   ```
2. Regenerate the article figures:
   ```sh
   uv run --frozen --extra reporting python article/generate_figures.py
   ```
3. Compile on Overleaf (upload `main.tex`, `references.bib`, and `figures/`) or locally with TeX Live / Tectonic:
   ```sh
   cd article
   pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```
