Frozen PICO checkbox layout and AE tables for Colab.

Layout release `layout-v1`: `boxes.json`, `template.json`, `config.json`, `canvas.jpg` (1024 x 932, 134 boxes).
AE release `ae-v1`: `pico_to_loinc.json`, `train.json` (Synthea + Mendeley co-occurrence, no clinic scans).

ARE 1.4 (CPU Colab `ARE_1.4.ipynb` / `colab_are.py`): Mendeley-only pair counts, Laplace-smoothed gates, no `rare` label. Flags extra/missing for InternVL; does not write a tick from correlation.
ARE 1.5 is the wide-missing hybrid (`ARE_1.5.ipynb`, `are_1_5_cell0.py` / `are_1_5_cell1.py`). Colab score dump: `results/pico-are-5/` (`are_score.json`, flags, ticks). Extra flags are tsh only; missing uses 1.3-wide neighbours.
