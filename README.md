# AI in S2S: Transformer Bias Correction

By [Esad Kopru](https://www.ekopru.com/). Reuse only with credit: see [Credit and reuse](#credit-and-reuse).

<div align="center">
  <img src="assets/results.png" alt="Line chart of 365 unseen days: the Transformer follows the simulated truth, while the raw forecast runs late and stays too warm from summer to winter" width="800">
</div>

*The first year of the test period. Truth and forecast are simulated.*

## Overview
This demonstration project designs, trains, and evaluates a Transformer that corrects the bias of a simulated daily temperature forecast, as a small example of subseasonal-to-seasonal (S2S) calibration. S2S forecasts look weeks to months ahead.

Dynamical climate models (like NOAA's CFSv2) often exhibit persistent biases—such as amplitude underestimation or constant offsets—when predicting weeks to months in advance. The simulated forecast has three errors of this kind: its seasonal cycle is too weak, it runs 20 days late, and it is 3 °C too warm on average. It also follows the simulated weather (warm and cold spells that last a few days), but at half strength. A PyTorch Transformer learns to map it to the simulated truth.

No real forecast and no real weather data are used. There are no start dates and no lead times: the forecast is one series, one value per day. It follows the weather of the same day far better than a real S2S forecast could.

## Key Features
* **Transformer Architecture**: A small sequence-to-sequence Transformer in PyTorch with positional encoding, linear projections, and two multi-head attention layers.
* **Statistical Modeling & Bias Correction**: Removes an amplitude error, a time lag, and a constant offset, which lowers the error (RMSE) on unseen days from 4.27 to 0.76 °C.
* **Data Pipeline**: Turns the simulated daily series into sliding 30-day windows, split in time so that no test day appears in training.
* **Evaluation**: Compares the Transformer with the raw forecast, two simple corrections, and an average year, using the error, a scatter plot, and a density plot.

## Results

| Correction | RMSE | Mean error |
| --- | ---: | ---: |
| Raw forecast | 4.27 °C | +3.00 °C |
| Straight line (same day) | 2.53 °C | +0.02 °C |
| Average year (no forecast) | 0.98 °C | +0.07 °C |
| Linear regression (same 30 days) | 0.88 °C | +0.03 °C |
| **Transformer (same 30 days)** | **0.76 °C** | **+0.14 °C** |

RMSE (root mean square error) is the typical size of the error; smaller is better. The test period is the last fifth of ten simulated years.

The average year is the reference: the mean of the truth for each day of the year in the training period, without any forecast. The Transformer is better than that, because it removes the three errors and keeps the part of the weather that the forecast knows. A straight line sees one day at a time, so it cannot tell that the forecast runs late.

A linear regression on the same 30 days comes close. The Transformer is 0.12 °C better here, and 0.13 and 0.05 °C better with two other random seeds.

<div align="center">
  <img src="assets/error_dist.png" alt="Density chart of the errors: raw forecast, linear regression, and Transformer" width="400">
  <img src="assets/scatter.png" alt="Scatter chart of forecast against truth: raw forecast and Transformer" width="400">
</div>

*First chart: the errors of the Transformer center close to 0. Second chart: its values lie along the ideal 1:1 line, while the raw forecast forms a loop, because it runs late.*

## Repository Structure

- `src/transformer_bias_correction.py`: The complete PyTorch implementation. Contains the data generation, Transformer definition, training loop, and plotting scripts.
- `notebooks/transformer_bias_correction.ipynb`: The same code as a Jupyter Notebook, saved without its outputs.
- `index.html`: The static render of the Jupyter Notebook outputs (including all charts and training logs).
- `assets/*.png`: Charts drawn by the script: the simulated data, the training loss, and the evaluation.

## View the Notebook Online
The execution logs, code, and output charts are fully visible via GitHub Pages at:
[https://efkopru.github.io/transformer-bias-correction/](https://efkopru.github.io/transformer-bias-correction/)

## Getting Started

### Prerequisites
- Python 3.10+
- PyTorch
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook / Jupytext

### Running the Pipeline
You can run the script directly (a few minutes on a CPU). It writes its charts to `assets/` and shows them; close each chart window to continue:
```bash
python src/transformer_bias_correction.py
```
Or view and run the notebook:
```bash
jupyter notebook notebooks/transformer_bias_correction.ipynb
```

## Credit and reuse

© 2026 Esad Kopru. Reuse only with credit. You may quote, copy, share, or adapt any part of this work, including its code, text, figures, and the notebook with its web page, only with this reference:

> Esad Kopru, *AI in S2S: Transformer Bias Correction*, 2026, https://github.com/efkopru/transformer-bias-correction

[LICENSE.md](LICENSE.md) has the full rules, and lists the material from others that needs its own credit.
