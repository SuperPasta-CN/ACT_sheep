# What Transfers in Action Chunking?

English workshop manuscript about a single SO-101 arm, a plush toy and a basket. This is a venue-neutral draft. No affiliation, venue or acceptance is claimed.

## Compile

Run the build from this directory or upload its contents to Overleaf. Select `main.tex` as the main file and pdfLaTeX as the compiler. Run twice locally.

```sh
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

The output is `main.pdf`. A standard TeX Live or MiKTeX installation needs Latin Modern, graphics, geometry, AMS math and symbols, booktabs, caption, microtype, TikZ, xcolor and hyperref. References live in `references.tex`. No BibTeX, network, Python, dataset, hardware, custom font file or shell escape is needed to compile. Use the `authorline` macro and the PDF metadata in `main.tex` to change author information. Check the target workshop's anonymity, page and style rules before submission.

## Recalculate tables and plots

```sh
python reproduce.py
python reproduce.py --figures
```

The first command reports all tabulated means and threshold events. The optional second command regenerates the three TikZ inputs. Both use only Python 3.9+ and its standard library. Run pdfLaTeX twice again after changing any figures. Table entries in the manuscript are static.

- `data/window_scores.csv` contains 242 per-window rows. All 158 unique windows have 50k results. The paired 42-window subset has additional 15k and 35k results. The suffix is the horizon in recorded steps. The hold columns repeat the current measured state. Five arm coordinates share degree units. The sixth uses opening units.
- `data/demonstrations.csv` gives the 54 episode lengths and wrist flexion at zero-based frame 15.
- `data/grippers.csv` gives measured opening for six archived robot runs. Blank cells follow the last frame in a run.
- `data/outcomes.csv` gives retrospective labels, frame counts and evidence indices. R0 corresponds to rollout, R1 through R5 to rollout1 through rollout5. The selected JPEGs in `figures/` come from those local recordings. A frame index is a sample index, not wall-clock time.
- `figures/arm.tex`, `figures/grip.tex` and `figures/trace.tex` are generated, editable vector figures.

Raw videos, credentials, full training data and checkpoints are intentionally excluded. The CSVs support independent aggregation and auditing of reported results. Regenerating the original policy predictions requires the private dataset, model weights and preprocessing statistics. Review all embedded images before any public release.
