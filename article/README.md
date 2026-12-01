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
3. Compile from the repository root with one command (uses the first of `tectonic`, `latexmk`,
   `pdflatex` + `bibtex` or `xelatex` + `bibtex` found on `PATH`; no PyTorch or data needed):
   ```sh
   uv run run latex                        # writes article/main.pdf
   uv run run latex --regenerate-figures   # steps 2 and 3 together
   uv run run latex --clean                # remove auxiliary files afterwards
   ```
   Or upload `main.tex`, `references.bib` and `figures/` to Overleaf, or run
   `pdflatex main && bibtex main && pdflatex main && pdflatex main` inside `article/`.

## Editing the article

The article is shared work: Kıraç leads the draft, and Kıraç, Arda and Davut all edit and review
it. Edit `main.tex` (and `references.bib`), never `main.pdf` directly; rebuild the PDF with
`run latex` and describe what you changed in the pull request.
