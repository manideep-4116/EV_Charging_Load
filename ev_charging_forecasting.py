
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import datetime

# ------------------------
# 1. Generate Synthetic Dataset
# ------------------------
np.random.seed(42)
date_rng = pd.date_range(start="2024-01-01", end="2024-06-30", freq="H")
load = (50 + 10*np.sin(2*np.pi*date_rng.hour/24) +
        5*np.sin(2*np.pi*date_rng.dayofyear/365) +
        np.random.normal(0, 5, len(date_rng)))
df = pd.DataFrame({"timestamp": date_rng, "load_kWh": load})

# Save dataset
df.to_csv("ev_hourly_load.csv", index=False)

# ------------------------
# 2. Exploratory Data Analysis (EDA)
# ------------------------
df["date"] = df["timestamp"].dt.date
df["hour"] = df["timestamp"].dt.hour

# Plot hourly load (first 30 days)
plt.figure(figsize=(12,5))
plt.plot(df["timestamp"][:24*30], df["load_kWh"][:24*30])
plt.title("EV Charging Load (First 30 Days)")
plt.xlabel("Date")
plt.ylabel("Load (kWh)")
plt.savefig("hourly_first_30_days.png")
plt.close()

# Daily Aggregated Load (first 120 days)
daily = df.groupby("date")["load_kWh"].sum()
plt.figure(figsize=(12,5))
plt.plot(daily[:120])
plt.title("Daily EV Charging Load (First 120 Days)")
plt.xlabel("Date")
plt.ylabel("Daily Load (kWh)")
plt.savefig("daily_first_120_days.png")
plt.close()

# Average load by hour
avg_hourly = df.groupby("hour")["load_kWh"].mean()
plt.figure(figsize=(8,5))
avg_hourly.plot(kind="bar")
plt.title("Average Load by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Avg Load (kWh)")
plt.savefig("avg_load_by_hour.png")
plt.close()

# ------------------------
# 3. Forecasting with Linear Regression
# ------------------------
df["t"] = np.arange(len(df))  # time index
train = df.iloc[:-24*14]   # train on all but last 14 days
test = df.iloc[-24*14:]    # test = last 14 days

X_train = train[["t"]]
y_train = train["load_kWh"]
X_test = test[["t"]]
y_test = test["load_kWh"]

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Plot actual vs predicted
plt.figure(figsize=(12,5))
plt.plot(test["timestamp"], y_test, label="Actual")
plt.plot(test["timestamp"], y_pred, label="Predicted")
plt.title("Actual vs Predicted Load (Last 14 Days)")
plt.xlabel("Date")
plt.ylabel("Load (kWh)")
plt.legend()
plt.savefig("actual_vs_predicted_14days.png")
plt.close()

# ------------------------
# 4. Model Performance
# ------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
metrics = pd.DataFrame([{"MAE": mae, "RMSE": rmse}])
metrics.to_csv("model_summary.csv", index=False)

print("Model Performance:")
print(metrics)
