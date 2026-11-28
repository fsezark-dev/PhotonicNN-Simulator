# PhotonicNN-Simulator

A Python simulator for noisy analog photonic hardware. It models how device imperfections change the output of neural network layers, and measures how much of each imperfection a layer can tolerate before accuracy suffers.

> **Status:** v1, research prototype. Part of ongoing work toward a noise-aware compiler that maps AI models onto photonic chips.

---

## Why this exists

Photonic chips promise fast, energy-efficient matrix math, but real devices are imperfect. Fabrication variation, thermal drift, converter resolution, and analog noise push the computed result away from the ideal one. Most compilers ignore this noise when deciding where each part of a model should run.

`PhotonicNN-Simulator` is a first step toward fixing that. It simulates a photonic compute tile, injects six different hardware noise sources, and runs a per-layer sensitivity sweep. The result tells you which layers are fragile and which are robust, so workloads can be split sensibly across GPU, ASIC, and photonic hardware.

## Installation

```bash
git clone https://github.com/fsezark-dev/PhotonicNN-Simulator.git
cd PhotonicNN-Simulator
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the full pipeline (baseline, noise experiments, tolerance analysis, report):

```bash
python simulator/Scripts/run_all.py
```

Run the tests:

```bash
pytest simulator/Tests
```

Outputs are written to `results/` (data) and `figures/` (plots).

## Project structure

```
PhotonicNN-Simulator/
├── simulator/
│   ├── Scripts/
│   │   ├── baseline.py
│   │   ├── noise.py
│   │   ├── tile.py
│   │   ├── tolerance.py
│   │   ├── experiments.py
│   │   ├── report.py
│   │   └── run_all.py
│   ├── Tests/
│   │   ├── test_baseline.py
│   │   ├── test_noise.py
│   │   ├── test_tile.py
│   │   ├── test_tolerance.py
│   │   ├── test_experiments.py
│   │   └── test_report.py
│   └── __init__.py
├── figures/            # generated plots
├── results/            # generated result data
├── __init__.py
├── .gitignore
├── requirements.txt
└── README.md
```

## What each script does

| File | Purpose |
|------|---------|
| `tile.py` | Defines the simulated photonic compute tile, the basic hardware unit that performs a matrix operation. |
| `noise.py` | Implements the hardware noise sources applied to the tile (see the table below). |
| `baseline.py` | Runs the ideal, noise-free computation. This is the reference that every noisy run is compared against. |
| `tolerance.py` | Measures how much of each noise source a layer can take before accuracy drops past the 1% budget. |
| `experiments.py` | Defines and runs the experiments, including the per-layer sensitivity sweep across noise levels. |
| `report.py` | Collects experiment results and produces the summary tables and plots saved to `results/` and `figures/`. |
| `run_all.py` | Entry point. Runs baseline, experiments, tolerance analysis, and report generation in order. |


## Noise sources studied

| Noise source | What it models | Swept parameter |
|--------------|----------------|-----------------|
| ADC resolution | Precision loss when converting the optical output back to digital | Bits |
| DAC resolution | Precision loss when converting digital inputs to analog signals | Bits |
| Thermal crosstalk | Heat from one element leaking into its neighbours | Leak fraction |
| Hardware drift | Slow change of the programmed weights over time | Fraction of weight std per hour |
| Fabrication variation | Chip-to-chip manufacturing differences in each device | Relative standard deviation |
| Readout noise | Random noise on the measured output | Fraction of full scale |

## Method

- Each noise source is swept on its own, applied to **Layer 0**, **Layer 1**, or **both layers**.
- Sensitivity is the **mean accuracy drop in percentage points** compared with the noise-free baseline.
- A **1% accuracy-drop budget** (red dashed line) marks the limit of acceptable degradation.
- Every point is the mean over **5 independently trained models**. Error bars show the standard error across those models.
- Each figure has two panels: the full accuracy-drop curve on the left, and a zoomed view of the region where curves cross the 1% budget on the right.
- Small negative values are not real improvements. They are run-to-run noise around zero.

## Results

All values below are read from the plots, so treat them as approximate.

### ADC resolution

![ADC resolution sweep](figures/adc_bits.png)

Accuracy collapses at 2 bits (drops of roughly 50 points or more) and recovers quickly as resolution increases. Layer 0 is the most tolerant and stays inside the budget from 4 bits. Layer 1 and both layers together need 5 bits. At 6 bits the drop is essentially zero for every configuration.

### DAC resolution

![DAC resolution sweep](figures/dac_bits.png)

DAC resolution is slightly more forgiving than ADC resolution. All configurations are inside the budget at 4 bits and above, although both layers together sit right at the 1% line at 4 bits, so 5 bits is the safe choice. Layer 1 is far more sensitive than Layer 0 at very low resolution (2 bits).

### Thermal crosstalk

![Thermal crosstalk sweep](figures/crosstalk.png)

This is the mildest noise source. Everything stays under the budget up to a leak fraction of 0.1, and the budget is crossed somewhere between 0.1 and 0.2. At 0.2 the combined drop is about 4 points. The error bars at 0.2 are wide, and Layer 0 and Layer 1 are hard to tell apart.

### Hardware drift

![Hardware drift sweep](figures/drift.png)

Drift is harmless at small rates (0.1 or below) but degrades very quickly past 0.3. At a drift of 1.0 the combined drop is around 50 points. Layer 0 is the most robust and Layer 1 is noticeably more fragile. The budget is crossed between 0.1 and 0.3 for every configuration.

### Fabrication variation

![Fabrication variation sweep](figures/fabrication.png)

Up to a relative standard deviation of 0.1, the drop is within the budget for every configuration. Beyond that it grows steeply. At 0.2, Layer 1 and both layers together are already past the budget, while Layer 0 stays inside it until somewhere above 0.2. Layer 0 is clearly the most tolerant layer.

### Readout noise

![Readout noise sweep](figures/readout_noise.png)

Readout noise is the most demanding constraint. Both layers together cross the budget at around 0.02 to 0.03 of full scale, and Layer 1 shortly after. Layer 0 holds on until about 0.05. At 0.1 the combined drop is above 13 points.

## Findings

| Noise source | Largest tested setting within budget (both layers) |
|--------------|-----------------------------------------------------|
| ADC resolution | 5 bits |
| DAC resolution | 5 bits (4 bits is borderline) |
| Thermal crosstalk | 0.1 leak fraction |
| Hardware drift | 0.1 of weight std per hour |
| Fabrication variation | 0.1 relative std |
| Readout noise | 0.02 of full scale |

- **Layers differ in sensitivity.** Layer 0 is the most robust to ADC, DAC, drift, fabrication, and readout noise. Layer 1 is consistently more fragile. This is the per-layer information a noise-aware compiler needs when deciding what to place on photonic hardware.
- **Errors compound.** Applying noise to both layers is always at least as bad as either layer alone.
- **Readout noise and converter resolution are the tightest constraints.** Crosstalk is the most forgiving.
