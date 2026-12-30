# AI in S2S: Transformer Bias Correction

By [Esad Kopru](https://www.ekopru.com/). Reuse only with credit: see [Credit and reuse](#credit-and-reuse).

<div align="center">
  <img src="assets/results.png" alt="Bias Correction Results" width="800">
</div>

*The first 100 test values: overlapping 30-day windows one after another, so the lines jump back after every 30 values. The truth is simulated, not ERA5.*

## Overview
This demonstration project designs, trains, and evaluates a Transformer that reduces the bias of a simulated daily temperature forecast, as a small example of Subseasonal-to-Seasonal (S2S) calibration.

Dynamical climate models (like NASA's or NCEP CFSv2) often exhibit persistent biases—such as amplitude underestimation or constant offsets—when predicting weeks to months in advance. This project implements a PyTorch Transformer that learns to map raw, biased forecasts into a "ground truth" target sequence (analogous to ERA5 reanalysis data).

## Key Features & Skills Demonstrated
* **Transformer Architectures**: Built a custom Sequence-to-Sequence PyTorch Transformer equipped with positional encoding, fully connected projections, and multiple multi-head attention layers.
* **Statistical Modeling & Bias Correction**: Trained the model against a simulated truth to correct a biased forecast, which lowered the RMSE on the test set from 6.13 to 3.43 °C.
* **Data Pipelines**: Processed simulated continuous time series into sliding context windows, framing the dataset for temporal self-attention.
* **Evaluation Metrics**: Used Root Mean Squared Error (RMSE), a scatter plot, and a density plot of the errors to compare the corrected forecast with the raw forecast.

## Results
On the test set, roughly the last two of ten simulated years, the Transformer reduces the error of the raw forecast but does not fully remove its bias. The raw forecast is on average 5.6 °C too cold, and the corrected forecast is still about 3 °C too cold. The simulated truth drifts warmer over the years, but the forecast does not. The model sees only the forecast, so it cannot follow that drift. The corrected values also level off near 28 °C while the truth reaches 34 °C, so the warmest days stay underestimated.

* **RMSE of Raw Forecast:** `6.13` °C
* **RMSE of Transformer Corrected Forecast:** `3.43` °C

<div align="center">
  <img src="assets/error_dist.png" alt="Error Distribution" width="400">
  <img src="assets/scatter.png" alt="Scatter Plot" width="400">
</div>

*The Kernel Density Estimate (left) shows that the correction moves the errors closer to 0, although nearly all stay below it. In the Scatter Plot (right), the Corrected Forecast lies closer to the Ideal 1:1 prediction line than the Raw Forecast and levels off at high temperatures.*

## Repository Structure

- `src/transformer_bias_correction.py`: The complete PyTorch implementation. Contains the data generation, Transformer definition, training loop, and plotting scripts.
- `notebooks/transformer_bias_correction.ipynb`: The same code as a Jupyter Notebook, saved without its outputs.
- `index.html`: The static render of the Jupyter Notebook outputs (including all charts and training logs).
- `assets/*.png`: Charts drawn by the script: the simulated data, the training loss, and the evaluation.

## View the Notebook Online
The execution logs, code, and output charts are fully visible via GitHub Pages at:
[https://efkopru.github.io/transformer-bias-correction/](https://efkopru.github.io/transformer-bias-correction/)

## Credit and reuse

© 2026 Esad Kopru. Reuse only with credit. You may quote, copy, share, or adapt any part of this work, including its code, text, figures, and the notebook with its web page, only with this reference:

> Esad Kopru, *AI in S2S: Transformer Bias Correction*, 2026, https://github.com/efkopru/transformer-bias-correction

[LICENSE.md](LICENSE.md) has the full rules, and lists the material from others that needs its own credit.
