# Build Instructions

Compile from this folder so the bibliography and the local GeCoIn template path
resolve correctly.

Preferred:

```bash
latexmk -pdf main_gecoin.tex
```

Manual BibTeX flow:

```bash
pdflatex main_gecoin.tex
bibtex main_gecoin
pdflatex main_gecoin.tex
pdflatex main_gecoin.tex
```

Files added for the paper:

- `main_gecoin.tex`
- `spec2vision.bib`
- `reviewer_facing_supplement.tex`

The paper uses the CEUR/GeCoIn class from
`docs/spec2vision/Template_for_submissions_to_GeCoIn_2026/`.

## Sync Results Before Build

Rerun the current paper benchmark and regenerate the paper report if you want a
fresh derived summary before editing the manuscript:

```bash
uv run python tooling/scripts/spec2vision/run_paper_experiment.py \
  --config research/cv-bench/experiments/paper_experiment.yaml \
  --artifact-root artifacts/spec2vision \
  --summary-output research/cv-bench/experiments/paper_experiment_run_summary.json

uv run python tooling/scripts/spec2vision/generate_phase2_paper_report.py \
  --config research/cv-bench/experiments/paper_experiment.yaml \
  --artifact-root artifacts/spec2vision \
  --run-summary research/cv-bench/experiments/paper_experiment_run_summary.json \
  --output-markdown docs/spec2vision/phase2_paper_experiment_report.md \
  --output-json research/cv-bench/experiments/phase2_paper_experiment_report.json
```

The checked-in manuscript keeps tables directly in `main_gecoin.tex`. Compiled
PDFs and bulky derived result snapshots are intentionally not tracked in the
anonymous repository.
