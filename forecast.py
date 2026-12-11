"""Predictive Analytics Using Historical Data: clean -> explore -> model -> evaluate -> forecast."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

HORIZON = 12
# ------------------------------------------------------------------ 1. CLEAN & PREPROCESS
raw = pd.read_csv("raw_sales_history.csv", parse_dates=["month"])
log = [f"Raw rows: {len(raw)}"]
df = raw.drop_duplicates("month").sort_values("month").set_index("month")
log.append(f"Duplicate months removed: {len(raw)-len(df)}")
log.append(f"Missing values found: {int(df.sales.isna().sum())}")
# outliers: compare each point with the median of the same calendar month +-> robust z-score on ratio to 5-month rolling median
ratio = df.sales / df.sales.rolling(5, center=True, min_periods=3).median()
out = (ratio > 2) | (ratio < .4)
log.append(f"Outliers flagged (>2x local median): {int(out.sum())} -> {[d.strftime('%Y-%m') for d in df.index[out]]}")
clean = df.sales.mask(out).interpolate(method="linear").round(0)
clean.name = "sales"
clean.to_csv("clean_sales_history.csv")
fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(df.sales, "o-", ms=3, color="#d9534f", alpha=.6, label="Raw"); ax.plot(clean, color="#2347c5", label="Cleaned")
ax.set_title("Raw vs. cleaned monthly sales"); ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("01_cleaning.png", dpi=130); plt.close()

# ------------------------------------------------------------------ 2. EXPLORE (trend / seasonality)
trend = clean.rolling(12, center=True).mean()
seasonal_idx = (clean / trend).groupby(clean.index.month).mean()
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(clean, alpha=.5, label="Sales"); ax[0].plot(trend, lw=2.5, color="red", label="12-month trend"); ax[0].legend(); ax[0].set_title("Trend"); ax[0].grid(alpha=.3)
ax[1].bar(seasonal_idx.index, seasonal_idx.values, color="#1fa971"); ax[1].axhline(1, color="k", lw=.8); ax[1].set_title("Seasonal index by month (1.0 = average)"); ax[1].set_xticks(range(1, 13))
plt.tight_layout(); plt.savefig("02_trend_seasonality.png", dpi=130); plt.close()

# ------------------------------------------------------------------ 3. MODELS
def cal_features(idx, t0):
    t = np.arange(len(idx)) + t0
    X = pd.DataFrame({"t": t}, index=idx)
    for m in range(2, 13): X[f"m{m}"] = (idx.month == m).astype(int)
    X["shock_2020"] = ((idx >= "2020-03-01") & (idx <= "2020-08-01")).astype(int)   # structural break (pandemic dip)
    return X

def fit_predict_regression(train, future_idx):
    """Linear trend + month dummies (multiplicative via log)."""
    Xtr = cal_features(train.index, 0); mdl = LinearRegression().fit(Xtr, np.log(train.values))
    Xf = cal_features(future_idx, len(train)); return np.exp(mdl.predict(Xf)), np.exp(mdl.predict(Xtr)), len(train)

def lag_row(hist, d, t):
    return [hist[-1], hist[-2], hist[-3], hist[-12], np.mean(hist[-3:]), np.mean(hist[-12:]), np.sin(2*np.pi*d.month/12), np.cos(2*np.pi*d.month/12), t]

def fit_predict_gbm(train, future_idx):
    """Gradient boosting on lag features, recursive multi-step forecast."""
    hist = list(train.values); X, y = [], []
    for i in range(12, len(train)):
        X.append(lag_row(hist[:i], train.index[i], i)); y.append(hist[i])
    mdl = GradientBoostingRegressor(n_estimators=300, learning_rate=.05, max_depth=3, subsample=.8, random_state=0).fit(X, y)
    preds = []
    for k, d in enumerate(future_idx):
        p = mdl.predict([lag_row(hist, d, len(train) + k)])[0]; preds.append(p); hist.append(p)
    return np.array(preds), None, None

def fit_predict_snaive(train, future_idx):
    """Baseline: same month last year x average YoY growth."""
    g = train.iloc[-12:].sum() / train.iloc[-24:-12].sum()
    return train.iloc[-12:].values[:len(future_idx)] * g, None, None

models = {"Seasonal Naive (baseline)": fit_predict_snaive, "Linear Trend + Seasonality": fit_predict_regression, "Gradient Boosting (lags)": fit_predict_gbm}

# ------------------------------------------------------------------ 4. EVALUATE: hold out last 12 months + rolling-origin check
train, test = clean.iloc[:-HORIZON], clean.iloc[-HORIZON:]
def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=np.sqrt(mean_squared_error(y, p)), MAPE=np.mean(np.abs((y - p) / y)) * 100)
res, preds = {}, {}
for n, f in models.items():
    p = f(train, test.index)[0]; preds[n] = p; res[n] = metrics(test.values, p)
# rolling origin: 3 folds of 12 months each (train up to 2022, 2023, 2024 -> forecast the next year)
cv = {n: [] for n in models}
for cut in (-36, -24, -12):
    tr = clean.iloc[:cut]; te = clean.iloc[cut:(cut + 12) or None]
    for n, f in models.items(): cv[n].append(metrics(te.values, f(tr, te.index)[0])["MAPE"])
tbl = pd.DataFrame(res).T.round(2); tbl["CV MAPE (3 folds)"] = [np.mean(cv[n]) for n in tbl.index]; tbl["CV MAPE (3 folds)"] = tbl["CV MAPE (3 folds)"].round(2)
tbl.to_csv("model_comparison.csv"); print(tbl.to_string())
best = tbl["CV MAPE (3 folds)"].idxmin(); print("Best model (lowest rolling-origin MAPE):", best)

fig, ax = plt.subplots(figsize=(12, 4.5)); ax.plot(clean.iloc[-36:], "k", lw=2, label="Actual")
for n, p in preds.items(): ax.plot(test.index, p, "--", lw=2, label=f"{n} (MAPE {res[n]['MAPE']:.1f}%)")
ax.axvline(test.index[0], color="gray", ls=":"); ax.set_title("Hold-out evaluation: last 12 months"); ax.legend(fontsize=8); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("03_model_evaluation.png", dpi=130); plt.close()

# ------------------------------------------------------------------ 5. FINAL FORECAST (refit on all data)
future_idx = pd.date_range(clean.index[-1] + pd.offsets.MonthBegin(1), periods=HORIZON, freq="MS")
fc = models[best](clean, future_idx)[0]
# 80% interval from hold-out error spread
resid_pct = (test.values - preds[best]) / preds[best]; sd = resid_pct.std(ddof=1)
lo, hi = fc * (1 - 1.28 * max(sd, .03)), fc * (1 + 1.28 * max(sd, .03))
out_df = pd.DataFrame({"forecast": fc.round(0), "lower_80": lo.round(0), "upper_80": hi.round(0)}, index=future_idx.strftime("%Y-%m")); out_df.index.name = "month"
out_df.to_csv("forecast_2026.csv"); print(out_df.to_string())
yoy = fc.sum() / clean.iloc[-12:].sum() - 1
print(f"2026 forecast total: {fc.sum():,.0f} ({yoy*100:+.1f}% vs 2025)")

fig, ax = plt.subplots(figsize=(12, 5)); ax.plot(clean.iloc[-48:], color="#2347c5", lw=2, label="History")
ax.plot([clean.index[-1], *future_idx], [clean.iloc[-1], *fc], color="#e4572e", lw=2.5, marker="o", label="Forecast"); ax.fill_between(future_idx, lo, hi, color="#e4572e", alpha=.2, label="80% interval")
ax.yaxis.set_major_formatter(lambda v, _: f"₹{v/1e6:.1f}M"); ax.set_title(f"12-month sales forecast – {best}"); ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("04_forecast_2026.png", dpi=130); plt.close()
open("cleaning_log.txt", "w").write("\n".join(log)); print("\n".join(log))
