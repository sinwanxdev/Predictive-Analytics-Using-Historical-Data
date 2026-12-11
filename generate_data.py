"""Creates a deliberately imperfect monthly sales history (raw_sales_history.csv, 2018-2025)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(11)
dates = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
t = np.arange(len(dates))
season = np.array([.88, .85, .95, 1.0, 1.02, .93, .90, .97, 1.05, 1.18, 1.30, 1.22])[dates.month - 1]
sales = (400000 + 6500 * t) * season * rng.normal(1, .04, len(t))
# COVID-like dip in 2020 for realism
sales[(dates >= "2020-04-01") & (dates <= "2020-07-01")] *= [.62, .70, .80, .90]
df = pd.DataFrame({"month": dates.strftime("%Y-%m-%d"), "sales": sales.round(0)})
df.loc[[14, 33, 58, 71], "sales"] = np.nan          # missing values
df.loc[[27, 80], "sales"] *= 4.5                     # data-entry errors (outliers)
df = pd.concat([df, df.iloc[[40, 41]]]).sample(frac=1, random_state=3)   # duplicates + shuffled order
df.to_csv("raw_sales_history.csv", index=False); print(df.shape)
