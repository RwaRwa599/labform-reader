# pico-layout

Frozen PICO checkbox layout and Colab notebooks for tick recognition (ARE + InternVL). ARE flags extras/missings; it does not write a tick from correlation.

**Layout (current files):** 123 named boxes, canvas **1024×860**.  
GitHub release `layout-v1` still serves these files. Its original blurb said 134 boxes / 932 px; that text is outdated. Do not retag the release.

**AE tables:** release `ae-v1` (`pico_to_loinc.json`, `train.json`). Copies live in `ae/`. Prefer the release for wget.

## Layout



| Path | Role |
|---|---|
| `layout/boxes.json` | 123 slugs |
| `layout/template.json` | OMRChecker template |
| `layout/config.json` | 1024×860 |
| `layout/canvas.jpg` | blank form |

## Notebooks

Open from `notebooks/` (old root Colab URLs no longer apply).

| Notebook | Runtime | Input | Colab |
|---|---|---|---|
| ARE 1.4 | CPU | OMR pages + boxes | [ARE_1.4](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/ARE_1.4.ipynb) |
| ARE 1.5 | CPU | same | [ARE_1.5](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/ARE_1.5.ipynb) |
| InternVL 1.3 | T4 | `pico-are-5.zip` | [InternVL_1.3](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/InternVL_1.3.ipynb) |
| InternVL 1.4 | T4 | `pico-are-5.zip` | [InternVL_1.4](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/InternVL_1.4.ipynb) |
| InternVL 2.0 | T4 | `pico-are-5.zip` | [InternVL_2.0](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/InternVL_2.0.ipynb) |
| AE2 | CPU | OMR / assume.json | [AE2](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/AE2.ipynb) |
| AE dummy | CPU | geometry zip | [AE_dummy](https://colab.research.google.com/github/RwaRwa599/pico-layout/blob/main/notebooks/AE_dummy.ipynb) |

- InternVL 1.3: extras not sent; missing may add.
- InternVL 1.4: strict add; wide extra drop.
- InternVL 2.0: OMR fill-ratio lock (`conf_empty` / `conf_ticked`), not halved by ARE flags.

Python for those notebooks is under `colab/` (`are_1_5.py`, `internvl_2_0.py`, shared `install_gpu.py`).

## Results

`results/pico-are-5/` is the Colab ARE 1.5 JSON dump (Jaccard **0.629** on that zip’s gold). It is not the Lenovo 30-page table (ARE 1.5 ticks **0.830**, InternVL merge **0.739**).

## Archive

`archive/` holds Untitled9 scripts and InternVL 1.2 (`colab_internvl_are.py`).
