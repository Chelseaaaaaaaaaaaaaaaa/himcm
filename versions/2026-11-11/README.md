# 11/11 version — revised models and competition figures

This folder contains the revisions and figure redesign completed on **November 11, 2026**. The original code and figures remain at their original paths under `himcm/model/` and `himcm/figures/`, restored byte-for-byte from the starting repository version.

- `model/`: revised code, notebook, requirements and current CSV result aliases.
- `figures/revision/`: 12 competition-style charts, each in 450-dpi PNG and vector SVG.
- `figures/`: revised copies under older figure names for compatibility.
- `results/revision/`: revised numerical results and run metadata.
- `tests/`: 35 model checks.
- `data/`: independent copies of the original input data so this snapshot can run without changing originals.

The yellow operating-period shading in `figures/revision/q2b_station.png` is restored as requested. The other competition styling is retained in this dated version.

Run commands **from this dated folder**, not from the original `himcm/` root:

```bash
cd himcm/versions/2026-11-11
python3 model/refresh_figures.py
python3 -m unittest discover -s tests -v
```

To rerun calculations and figures:

```bash
python3 model/run_revision.py --stage all --refresh-model-csv
```

Use a Python environment with `model/requirements-revision.txt` installed. All default output paths stay inside this dated folder. The notebook also selects this version explicitly; restart an existing kernel if it previously imported the original models.

See `model/README.md` for model assumptions and `figures/README.md` for the figure catalogue. `version_manifest.json` records the original commit and the hashes of restored original files. No original inputs, code or figures are deleted or replaced by running the dated version with its default paths.
