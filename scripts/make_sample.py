"""Generate the SYNTHETIC sample dataset (no real customers). Seeded, reproducible."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 1500
plan = rng.choice(["basic", "standard", "premium"], n, p=[0.5, 0.35, 0.15])
region = rng.choice(["north", "south", "east", "west"], n)
tenure = rng.integers(1, 73, n)
support = rng.poisson(1.5, n)
monthly = np.round(np.select([plan == "basic", plan == "standard", plan == "premium"], [20, 45, 80]) + rng.normal(0, 5, n), 2)
usage = np.round(np.clip(rng.gamma(2.0, 8.0, n) + monthly * 0.2, 0, None), 1)
logit = -0.8 + 0.35 * support - 0.03 * tenure + (plan == "basic") * 0.6 - 0.01 * usage
churn = rng.random(n) < 1 / (1 + np.exp(-logit))
df = pd.DataFrame({
    "customer_id": [f"C{100000 + i}" for i in range(n)],
    "signup_date": (pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1400, n), unit="D")).strftime("%Y-%m-%d"),
    "plan": plan, "region": region, "tenure_months": tenure,
    "monthly_charge": monthly, "usage_hours": usage, "support_tickets": support,
    "currency": "USD", "churned": np.where(churn, "yes", "no"),
})
df.loc[rng.choice(n, 90, replace=False), "usage_hours"] = np.nan
df.loc[rng.choice(n, 40, replace=False), "region"] = np.nan
df.loc[rng.choice(n, 12, replace=False), "monthly_charge"] *= 8  # injected outliers
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)  # injected duplicates
out = Path(__file__).resolve().parent.parent / "sample_data" / "synthetic_customers.csv"
df.to_csv(out, index=False)
print(out, df.shape)
