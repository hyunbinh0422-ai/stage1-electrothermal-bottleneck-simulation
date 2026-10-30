# Electrothermal Bottleneck Simulation (n-type Si, synthetic doping maps)

Python code for the graduation thesis of Hyunbin Hwang (Daejeon Science High School, 2026):
*Current and Joule-Heating Concentration and Electrothermal Feedback in Bottleneck Structures of
n-Type Silicon Based on Synthetic Doping Maps*.

The model is a 2D, unit-thickness finite-volume electro-thermal simulation. It is meant for
relative comparison between synthetic structures, not for absolute prediction of a fabricated device.

## Contents

| Path | What it is |
| --- | --- |
| `stage1_electrothermal_simulation.py` | Stage 1 code (unchanged). Doping maps, Masetti mobility, conductivity, potential and temperature solvers, Stage 1 analyses. |
| `stage2/` | Stage 2 code, built on top of Stage 1 (imports it; its SHA-256 is checked before every run). |
| `tests/` | 31 tests (MMS order, energy balance, regression against Stage 1, coupled solver checks). |
| `results_stage2_v2/` | Not in the repository; created by `python -m stage2.run_all --part all` (CSV tables, figures, `GATE_REPORT.md`, `manifest.json`). |

What Stage 2 reuses from Stage 1: doping-map generation, conductivity (Masetti mobility), contact and
active-region masks, and the Stage 1 solvers as a regression baseline.
What Stage 2 adds: a half-cell finite-volume solver (second order at boundaries, total heat = I·V),
temperature- and field-coupled Picard iteration with velocity saturation, nonuniformity matching,
paired and bootstrap statistics, and the thesis figures.

### Stage 2 modules

| File | Role |
| --- | --- |
| `config.py` | Settings, seeds, and material constants with their sources |
| `solvers.py`, `metrics_ext.py` | Half-cell solver, Joule heat per control volume, metrics (F1, C_J, C_q, ...) |
| `verification.py` | MMS convergence, energy balance, solver regression |
| `stage1_reanalysis.py` | RQ1/RQ2: paired width comparison, grid/contact/percentile sensitivity |
| `matching.py` | RQ3: s_lnσ matching of random maps, structure comparison |
| `coupled.py` | Low-field thermal coupling (reference) |
| `fieldcoupled.py` | Velocity saturation: low field, field only, field + temperature at the same voltage |
| `analysis.py` | RQ4: feedback slopes K and bootstrap intervals |
| `grid_feedback.py` | Grid sensitivity of K (w = 4, 8, 12 um; three grids) |
| `figures.py`, `paper_figures.py`, `draw_fig1_fig2.py` | Result figures, single-column thesis figures, concept/procedure drawings |
| `report.py`, `run_all.py` | Gate report and command-line entry point |

## How to run

Python 3.12 or later.

```bash
python -m pip install -r requirements.txt
python -m pytest -q                     # 31 tests
python -m stage2.run_all --part all     # full Stage 2 run, about 30 minutes
python -m stage2.paper_figures          # thesis figures -> results_stage2_v2/figures_paper/
python -m stage2.grid_feedback          # grid sensitivity of K, about 10 minutes
```

Parts can also be run one at a time in this order:
`reanalysis`, `verify`, `match`, `coupled`, `field`, `analysis`, `figures`.

The Stage 1 script can still be run on its own:

```bash
python stage1_electrothermal_simulation.py
```

## Material constants and sources

| Quantity | Value | Source |
| --- | --- | --- |
| Low-field mobility | Masetti model, phosphorus parameters | Masetti et al., IEEE TED 30(7), 764 (1983), via Allpix Squared documentation |
| Velocity saturation (primary) | b = 1, v_sat = 1.03e7 (T/300 K)^-0.226 cm/s | Scharf & Klanner, JINST 10, C11008 (2015), Table 1(b) |
| Velocity saturation (comparison) | Jacoboni model; b = 2 (bounding) | Jacoboni et al., Solid-State Electron. 20, 77 (1977), via Allpix Squared; Caughey & Thomas (1967) |
| Intrinsic density | n_i from N_c N_v and E_g(T) = 1.17 − 4.73e-4 T²/(T + 636) eV | Ioffe Institute Si database |
| Thermal conductivity | 148 W/(m·K) | Glassbrenner & Slack, Phys. Rev. 134, A1058 (1964) |

All numbers in the thesis are read from the CSV files that this run writes to `results_stage2_v2/tables/`.
Bootstrap seed and instance seeds are fixed in `stage2/config.py`, so a rerun reproduces them.

## AI use

Stage 2 code was drafted with Codex (OpenAI) and corrected with Claude (Anthropic). 
The figures were produced with Claude.
The researcher decided the research questions, analysis direction and interpretation, and is responsible for the results.

## Citation

황현빈, *electrothermal-bottleneck-simulation*, GitHub repository, 2026.
https://github.com/hyunbinh0422-ai/electrothermal-bottleneck-simulation
