# Stage 1 Electrothermal Bottleneck Simulation

This repository contains the Python simulation code used for the Stage 1 study on current concentration and Joule-heating concentration in bottleneck-like conductive structures.

## Purpose

The code tests whether a narrower conductive bottleneck increases current concentration and Joule-heating concentration in an idealized two-dimensional electro-thermal model.

The model is intended for relative comparison between synthetic structures, not for absolute prediction of a fabricated device.

## Main File

- `stage1_electrothermal_simulation.py`  
  Main simulation script. It includes:
  - synthetic doping-map generation
  - conductivity conversion using a phosphorus-doped silicon mobility model
  - electric potential solving
  - face-based current density and Joule-heating calculation
  - temperature solving
  - bottleneck sweep
  - random/mixed-structure comparison
  - doping concentration sensitivity test
  - grid convergence check
  - fixed-voltage vs fixed-power comparison
  - numerical integrity checks

## Requirements

Install the required packages with:

```bash
pip install -r requirements.txt
```

Required Python packages:

- numpy
- pandas
- scipy
- matplotlib

## How to Run

Run the default analysis:

```bash
python stage1_electrothermal_simulation.py
```

By default, the script prints analysis results to the terminal and does not save CSV/JSON/Markdown files.

To save result files, run:

```bash
python -c "import stage1_electrothermal_simulation as sim; sim.main(save_outputs=True)"
```

## Modeling Scope

This code uses literature-scale material parameters for phosphorus-doped n-type silicon. The two-dimensional doping maps are synthetic structures such as bottleneck, random, and mixed maps. Therefore, the results should be interpreted as a test of the causal relationship between structure, current concentration, and Joule-heating concentration, rather than as a direct prediction for a specific fabricated device.

## Suggested Citation

황현빈, *Stage 1 Electrothermal Bottleneck Simulation Code*, GitHub repository, 2026.

Repository URL:

```text
https://github.com/YOUR_GITHUB_ID/stage1-electrothermal-bottleneck-simulation
```
