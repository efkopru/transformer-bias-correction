# Copyright 2026 Esad Kopru, https://github.com/efkopru/transformer-bias-correction. Reuse only with credit: see LICENSE.md.
# %% [markdown]
# # AI in S2S: Transformer Bias Correction
# 
# By Esad Kopru, 2026. Reuse only with credit: Esad Kopru, AI in S2S: Transformer Bias Correction, 2026, https://github.com/efkopru/transformer-bias-correction
# 
# **Transformer-based bias correction of a simulated daily temperature forecast, as a small example of subseasonal-to-seasonal (S2S) calibration.** S2S forecasts look weeks to months ahead.
# 
# We build a small Transformer in PyTorch and train it to map a biased forecast to the truth. Both series are simulated: no real forecast and no real weather data are used.

# %% [code]
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from torch.utils.data import DataLoader, TensorDataset

# Ensure assets directory exists
os.makedirs("assets", exist_ok=True)

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# One color per series in every chart
COLORS = {"truth": "black", "raw": "#f47230", "simple": "#8a8f94", "corrected": "#257de0"}

# %% [markdown]
# ## 1. Simulated Data
# We simulate ten years of daily temperature (the truth) and a forecast of it.
# - **Truth**: a seasonal cycle plus weather, that is, warm and cold spells that last a few days.
# - **Forecast**: it has three persistent errors. Its seasonal cycle is too weak (±7 °C instead of ±10 °C), it runs 20 days late, and it is 3 °C too warm on average. It also follows the weather, but at half strength, and has a little noise of its own.
# 
# There are no start dates and no lead times: the forecast is one series, one value per day. It follows the weather of the same day far better than a real S2S forecast could.

# %% [code]
days = 365 * 10 # 10 years of daily data
time = np.arange(days)

def seasonality(day):
    return np.sin(2 * np.pi * day / 365)

# Weather: each day keeps 80% of the day before and adds a new random step
weather = np.zeros(days)
for day in range(1, days):
    weather[day] = 0.8 * weather[day - 1] + 0.6 * np.random.randn()

# Truth: seasonal cycle + weather
truth = 15 + 10 * seasonality(time) + weather

# Forecast: weaker seasonal cycle, 20 days late, 3 °C too warm, the weather at half strength, plus its own noise
forecast = 18 + 7 * seasonality(time - 20) + 0.5 * weather + 0.5 * np.random.randn(days)

# Let's visualize the first year
plt.figure(figsize=(12, 5))
plt.plot(time[:365], truth[:365], label="Simulated truth", color=COLORS["truth"], linewidth=1.5)
plt.plot(time[:365], forecast[:365], label="Simulated raw forecast", color=COLORS["raw"], linewidth=1.5)
plt.title("Simulated Daily Temperature and Its Forecast (First Year)")
plt.xlabel("Day")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(True, alpha=0.4)
plt.savefig("assets/data_sample.png")
plt.show()

# %% [markdown]
# ## 2. Data Preparation for PyTorch
# We frame this as a sequence-to-sequence task: the model reads 30 days of the forecast and predicts the truth of the same 30 days.
# 
# The first 80% of the windows train the model and the last 20% test it. Training windows that share a day with the test period are left out, so every test day is new to the model.
# 
# The values are scaled to mean 0 and standard deviation 1. The scale comes from the training windows only.

# %% [code]
SEQ_LEN = 30 # 30 days of data at a time

def create_sequences(series, seq_len):
    windows = np.array([series[i:i+seq_len] for i in range(len(series) - seq_len)])
    return torch.tensor(windows, dtype=torch.float32).unsqueeze(-1)

X = create_sequences(forecast, SEQ_LEN)
y = create_sequences(truth, SEQ_LEN)

# Train/Test Split (80/20) without shared days
first_test = int(len(X) * 0.8)
last_train = first_test - SEQ_LEN + 1
X_train, y_train = X[:last_train], y[:last_train]
X_test, y_test = X[first_test:], y[first_test:]

# Scale with the training windows
x_mean, x_std = X_train.mean(), X_train.std()
y_mean, y_std = y_train.mean(), y_train.std()

train_dataset = TensorDataset((X_train - x_mean) / x_std, (y_train - y_mean) / y_std)
test_dataset = TensorDataset((X_test - x_mean) / x_std, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"Training windows: {len(X_train)}, test windows: {len(X_test)}")

# %% [markdown]
# ## 3. Transformer Model Architecture
# A lightweight Transformer encoder for sequence-to-sequence regression.

# %% [code]
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class S2SBiasCorrectionTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=32, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_linear = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=64, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_linear = nn.Linear(d_model, input_dim)

    def forward(self, src):
        # src shape: (batch, seq_len, 1)
        x = self.input_linear(src)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        out = self.output_linear(x)
        return out

model = S2SBiasCorrectionTransformer()
print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters.")

# %% [markdown]
# ## 4. Training Loop
# We train the model using Mean Squared Error (MSE) loss on the scaled values. The learning rate falls slowly to zero.

# %% [code]
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.002)

EPOCHS = 120
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
train_losses = []

for epoch in range(EPOCHS):
    model.train()
    batch_losses = []
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    scheduler.step()
    
    avg_loss = np.mean(batch_losses)
    train_losses.append(avg_loss)
    if (epoch+1) % 30 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(range(1, EPOCHS + 1), train_losses, color=COLORS["corrected"], linewidth=2)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE (scaled values)")
plt.xticks(range(0, EPOCHS + 1, 20))
plt.grid(True, alpha=0.4)
plt.savefig("assets/loss.png")
plt.show()

# %% [markdown]
# ## 5. Evaluation and Results
# We apply the trained Transformer to the test windows and compare it with two simple corrections fitted on the same training windows:
# - a **straight line** that corrects each day from the forecast of that day alone;
# - a **linear regression** that sees the same 30 days as the Transformer.
# 
# The **average year** is the reference: for each day of the year, the mean of the truth in the training period. It uses no forecast. A forecast is only worth using if it is better than that.
# 
# RMSE (root mean square error) is the typical size of the error: smaller is better.

# %% [code]
model.eval()
with torch.no_grad():
    scaled = torch.cat([model(batch_X) for batch_X, _ in test_loader])

# One row per test window, one column per day of the window
test_preds = (scaled * y_std + y_mean).squeeze(-1).numpy()
test_actuals = y_test.squeeze(-1).numpy()
test_raw = X_test.squeeze(-1).numpy()

train_raw = X_train.squeeze(-1).numpy()
train_actuals = y_train.squeeze(-1).numpy()

# Straight line: truth = offset + slope * forecast of the same day
slope, offset = np.polyfit(train_raw.ravel(), train_actuals.ravel(), 1)
test_line = offset + slope * test_raw

# Linear regression: each day of the window from all 30 forecast days
def with_constant(windows):
    return np.column_stack([windows, np.ones(len(windows))])

weights = np.linalg.lstsq(with_constant(train_raw), train_actuals, rcond=None)[0]
test_linear = with_constant(test_raw) @ weights

# Average year: the mean of the truth for each day of the year, from the training period only
train_days = last_train + SEQ_LEN - 1
average_year = np.array([truth[day:train_days:365].mean() for day in range(365)])
test_days = first_test + np.arange(len(X_test))[:, None] + np.arange(SEQ_LEN)
test_average = average_year[test_days % 365]

def report(name, pred):
    error = pred - test_actuals
    print(f"{name:38s} RMSE {np.sqrt(np.mean(error ** 2)):.2f} °C   mean error {np.mean(error):+.2f} °C")

report("Raw forecast", test_raw)
report("Straight line (same day)", test_line)
report("Average year (no forecast)", test_average)
report("Linear regression (same 30 days)", test_linear)
report("Transformer (same 30 days)", test_preds)

# %% [markdown]
# ### Visualizing the Correction
# The first year of the test period, one value per day: the first day of each test window.

# %% [code]
def rmse(pred):
    return np.sqrt(np.mean((pred - test_actuals) ** 2))

subset = 365
plt.figure(figsize=(14, 6))
plt.plot(test_actuals[:subset, 0], label='Simulated truth', color=COLORS["truth"], linewidth=1.5)
plt.plot(test_raw[:subset, 0], label=f'Raw forecast (test RMSE {rmse(test_raw):.2f} °C)', color=COLORS["raw"], linestyle='--', linewidth=1.5)
plt.plot(test_preds[:subset, 0], label=f'Transformer (test RMSE {rmse(test_preds):.2f} °C)', color=COLORS["corrected"], linewidth=2)

plt.title("Bias Correction on Unseen Days (Simulated Data)")
plt.xlabel("Day of the test period")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(True, alpha=0.4)
plt.savefig("assets/results.png")
plt.show()

# %% [markdown]
# ### Additional Error Analysis
# The distribution of the errors, and a scatter plot of forecast against truth for all test windows (every fifth value).

# %% [code]
error_raw = (test_raw - test_actuals).ravel()
error_linear = (test_linear - test_actuals).ravel()
error_corrected = (test_preds - test_actuals).ravel()

plt.figure(figsize=(10, 5))
sns.kdeplot(error_raw, label="Raw forecast", fill=True, color=COLORS["raw"], alpha=0.3)
sns.kdeplot(error_linear, label="Linear regression", fill=False, color=COLORS["simple"], linestyle="--", linewidth=2)
sns.kdeplot(error_corrected, label="Transformer", fill=True, color=COLORS["corrected"], alpha=0.4)
plt.axvline(0, color='black', linestyle='--', linewidth=1)
plt.title("Error Distribution (Forecast - Truth)")
plt.xlabel("Error (°C)")
plt.ylabel("Density")
plt.legend()
plt.grid(True, alpha=0.4)
plt.savefig("assets/error_dist.png")
plt.show()

plt.figure(figsize=(8, 8))
plt.scatter(test_actuals.ravel()[::5], test_raw.ravel()[::5], s=12, alpha=0.15, label="Raw forecast", color=COLORS["raw"])
plt.scatter(test_actuals.ravel()[::5], test_preds.ravel()[::5], s=12, alpha=0.15, label="Transformer", color=COLORS["corrected"])
# 1:1 line
low, high = test_actuals.min(), test_actuals.max()
plt.plot([low, high], [low, high], color='black', linestyle='--', label="Ideal (1:1)")
plt.title("Forecast Against Truth (Test Windows)")
plt.xlabel("Simulated truth (°C)")
plt.ylabel("Forecast (°C)")
legend = plt.legend()
for handle in legend.legend_handles:
    handle.set_alpha(1)
plt.grid(True, alpha=0.4)
plt.savefig("assets/scatter.png")
plt.show()

# %% [markdown]
# ## Conclusion
# On this simulated series, the Transformer removes the three errors of the forecast and keeps the part of the weather that the forecast knows. On the test windows the RMSE falls from 4.27 to 0.76 °C. That is better than an average year, which reaches 0.98 °C without any forecast.
# 
# A straight line stops at 2.53 °C: it sees one day at a time, so it cannot tell that the forecast runs late. A linear regression on the same 30 days reaches 0.88 °C. The Transformer is 0.12 °C better here, and 0.13 and 0.05 °C better with the random seeds 1 and 2.
# 
# The model was not tested on real forecasts or on maps.
