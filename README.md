# Micromirror neurons

Code and data for the paper *All-optical neurons from radiation pressure and total internal reflection*.

In a micromirror neuron, signal light tilts a micromirror on torsion hinges by radiation pressure. The tilt carries a
separate, brighter read beam across the critical angle of a prism, and total internal reflection turns the weighted sum of
the signal beams into a response much like a rectified linear unit. This repository holds the model of the neuron, the
scripts that train every network in the paper, and the scripts and data that draw its figures.

## Contents

| Folder | What it holds |
|---|---|
| `micromirror/` | The model: light passed by the prism and by a plain glass surface (`optics.py`), networks of micromirror neurons and the digital networks they are compared with (`network.py`), the nine tasks (`data.py`) and training (`training.py`) |
| `experiments/` | Scripts that train every network in the paper, with the learning rate of each setting (`settings.py`) |
| `figures/` | Scripts that draw Figs 1–5, Extended Data Figs 1–6, Extended Data Tables 1 and 2 and Supplementary Figs 1 and 2 |
| `data/` | The results behind the figures, and the test accuracy of every network in the paper (`networks.csv`) |
| `source_data/` | The values drawn in every figure of the paper, one workbook per figure with one sheet per panel |

## Installation

Python 3.10 or later.

```
python -m pip install -r requirements.txt
```

PyTorch with CUDA is needed to train the networks in reasonable time. The figures need only NumPy, pandas and Matplotlib.
They use Arial, or Liberation Sans where Arial is missing. If `pdffonts` (poppler) is installed, `figures/style.py` also
checks that the PDFs embed TrueType fonts only.

## Drawing the figures

```
cd figures
python fig2.py
```

Each script reads `data/` and writes the figure as SVG (text kept as text), PDF and PNG to `figures/output/`. The scripts
of the main and supplementary figures also write the values they draw as CSV, and `python source_data.py` then collects
the values of every figure into workbooks, one per figure with one sheet per panel, in `figures/output/source_data/`. The
workbooks of the paper are in `source_data/`. The figures in `figures/illustrations/` are renderings of the devices, used
as they are.

| Figure | Script | Data |
|---|---|---|
| Fig. 1 | `fig1.py` | computed in the script, renderings in `illustrations/` |
| Fig. 2 | `fig2.py` | `decision_maps.npz`, `two_dimensional_networks.npz`, `tasks_2d_and_vowels_*.csv`, `references_and_jitter_check.csv` |
| Fig. 3 | `fig3.py` | `clothing_network.npz`, `task_examples.npz`, `images_100_epochs_*.csv`, `tasks_2d_and_vowels_*.csv`, `references_and_jitter_check.csv` |
| Fig. 4 | `fig4.py` | `cascades_*.csv`, `cascade_light.csv`, `ankle_boot_*.csv`, `example_cascade*.npz`, `straightened_summary.csv`, `images_100_epochs_networks.csv`, `references_and_jitter_check.csv` |
| Fig. 5 | `fig5.py` | `thermal_jitter_*.csv`, `mirror_designs.csv`, `references_and_jitter_check.csv` |
| Extended Data Fig. 1 | `extended_data_fig1.py` | computed in the script |
| Extended Data Fig. 2 | `extended_data_fig2.py` | `swing_networks.csv` |
| Extended Data Fig. 3 | `extended_data_fig3.py` | `example_cascade.npz`, `light_limit_runs.json` |
| Extended Data Fig. 4 | `extended_data_fig4.py` | `cascades_networks.csv`, `cascades_layers.csv`, `cascades_deep_*.csv`, `cascades_without_light_limit_networks.csv` |
| Extended Data Fig. 5 | `extended_data_fig5.py` | `straightened_accuracy.csv`, `straightened_layers.csv`, `references_and_jitter_check.csv` |
| Extended Data Fig. 6 | `extended_data_fig6.py` | computed in the script |
| Extended Data Tables 1, 2 | `extended_data_tables.py` | typed in the script |
| Supplementary Fig. 1 | `supplementary_fig1.py` | `decision_maps.npz`, `two_dimensional_networks.npz` |
| Supplementary Fig. 2 | `supplementary_fig2.py` | `clothing_network.npz`, `task_examples.npz` |

## Training the networks

```
python experiments/single_layer.py
python experiments/thermal_jitter.py
python experiments/cascades.py
python experiments/references.py
python experiments/figure_data.py
python experiments/collect.py
```

The datasets are downloaded to `datasets/` the first time they are needed. Every network is written to `runs/` as a record
(settings, accuracies, the validation accuracy of every epoch) and, where a figure draws the network itself, its weights.
A finished network is skipped when a script runs again, so a script can be stopped and restarted. Options select parts of
the work, for example `--part`, `--tasks fashion` or `--seeds 0` (see `--help`).

| Script | Networks | Figures | Time on one NVIDIA L4 |
|---|---|---|---|
| `single_layer.py` | One layer of 64 micromirror neurons with the prism or a plain glass surface, swings of 30, 10, 3 and 1°, nine tasks | Figs 2, 3, Extended Data Fig. 2 | about 2.5 h |
| `thermal_jitter.py` | One layer at a 3° swing with thermal jitter of 1–30% of the swing | Fig. 5c | about 15 min |
| `cascades.py` | 1 to 32 layers, with and without the light limit of the fan-out, the straightened control, the digital networks and the checks of the 32-layer network | Fig. 4, Extended Data Figs 3–5 | about 11 h |
| `references.py` | Digital (ReLU) and linear networks of the same size, and the thermal-jitter check of Figs 2 and 3 | Figs 2–5, Extended Data Figs 2 and 5 | about 1.5 h |
| `figure_data.py` | Decision maps, the clothing network of Fig. 3, the ankle boot through the cascade of Fig. 4 | Figs 2–4, Supplementary Figs 1, 2 | minutes |
| `collect.py` | Collects all records into `runs/networks.csv` | | seconds |

`figure_data.py` writes its files to `runs/figure_data/` under the names of the files in `data/` that they replace. To draw
the figures from your own networks, copy them into `data/`.

## Notes on the training

- Learning rates were chosen by the validation accuracy of seed 0, on a ladder from 10⁻⁵ to 10⁻¹ in steps of about 3,
  and kept for seeds 1 to 4. Networks with the light limit use the rates of the same networks without it, and the networks
  of 16 and 32 layers were trained at the rates given in Methods. `experiments/settings.py` lists the rate of every setting,
  and the scripts train at these rates. `micromirror.training.choose_lr` repeats the choice.
- The networks of the paper were trained with earlier versions of this code, mostly on NVIDIA A100, L4 and T4 GPUs. For
  every setting, this code repeats their training step for step: on the same inputs it gives the same weights and
  accuracies after every epoch (checked on a CPU). On other hardware, the accuracy of a single network can differ by a few
  tenths of a point, and by up to about one point on the two spirals, within the spread between seeds.
- `data/networks.csv` lists all 813 networks of the paper with their settings and test accuracies, in the format that
  `collect.py` writes, so that new runs can be compared network by network.

## Data

| File | Content |
|---|---|
| `networks.csv` | Every network of the paper: experiment, task, kind, surface, swing, thermal jitter, read light, layers, whether noise and the limits were on while training, learning rate, seed and test accuracy with and without noise |
| `tasks_2d_and_vowels_networks.csv`, `_summary.csv` | One layer on the two-dimensional tasks and the vowels (300 epochs), per network and summarised |
| `images_100_epochs_networks.csv`, `_summary.csv` | One layer on the four image tasks (part A), the references of part B and the straightened cascades (part C), 100 epochs |
| `cascades_without_light_limit_networks.csv`, `_summary.csv` | Cascades of 1, 2, 4 and 8 layers without the light limit, and the digital networks with the same amplifier |
| `straightened_summary.csv`, `straightened_accuracy.csv`, `straightened_layers.csv` | The straightened control against the micromirror cascades |
| `light_limit_runs.json` | Eight-layer networks with the light limit for read light of 1.7, 3.4 and 6.8 mW and without it |
| `cascades_networks.csv`, `cascades_layers.csv` | Cascades with 6.8 mW of read light, 1 to 32 layers, per network and per layer |
| `cascades_deep_networks.csv`, `cascades_deep_layers.csv` | Further networks of 16 and 32 layers |
| `cascades_32_layer_checks.csv` | The 32-layer network trained without noise, without the swing and light limits, and without either |
| `references_and_jitter_check.csv` | Digital and linear networks (parts A and C) and the thermal-jitter check (part B) |
| `thermal_jitter_networks.csv`, `_summary.csv` | One layer at a 3° swing with thermal jitter |
| `swing_networks.csv` | The accuracies drawn in Extended Data Fig. 2 |
| `decision_maps.npz`, `two_dimensional_networks.npz` | Seed-0 networks of the two-dimensional tasks at a 1° swing and their decision maps |
| `clothing_network.npz` | The clothing network of Fig. 3a,b |
| `example_cascade.npz`, `example_cascade_layers.npz` | The eight-layer network without the light limit drawn in Fig. 4a, and the light of its layers |
| `ankle_boot_through_cascade.csv`, `ankle_boot_scores.csv` | The light of every neuron of the eight-layer network of Fig. 4 for one ankle boot, and its class scores |
| `cascade_light.csv` | Light per neuron and per operation of the 40 µm mirror design, checked by `fig4.py` |
| `mirror_designs.csv` | Light and time per operation of mirror designs at their thermal floor |
| `task_examples.npz` | The test images drawn in the figures |

Accuracies are in percent. Swings are in degrees, thermal jitter is given as a percentage of the swing and read light in mW.

## Citation

If you use this code or data, please cite the paper and this repository (`CITATION.cff` holds the details). The
repository is archived at Zenodo, and https://doi.org/10.5281/zenodo.25478901 leads to its latest version. Version
1.0.1, the version that the paper describes, has the DOI https://doi.org/10.5281/zenodo.25479069. To cite it: Liu, C.,
Peng, W., Mu, Y., Wang, H. & Li, G. Code and data for ‘All-optical neurons from radiation pressure and total internal
reflection’. Zenodo https://doi.org/10.5281/zenodo.25479069 (2026).

## License

The code is released under the MIT License (`LICENSE`). The data in `data/`, the workbooks in `source_data/` and the
renderings in `figures/illustrations/` are released under the Creative Commons Attribution 4.0 International License
(CC BY 4.0).
