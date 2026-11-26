"""Synthetic A/B test dataset generator."""
import numpy as np
import pandas as pd

DEVICES = ["Desktop", "Mobile", "Tablet"]
DEVICE_P = [0.45, 0.45, 0.10]
SOURCES = ["Organic", "Paid", "Social", "Email"]
SOURCE_P = [0.40, 0.25, 0.20, 0.15]
COUNTRIES = ["United States", "India", "United Kingdom", "Germany", "Canada", "Australia"]
COUNTRY_P = [0.30, 0.25, 0.15, 0.12, 0.10, 0.08]

# Small multipliers so segments differ realistically.
DEVICE_MULT = {"Desktop": 1.10, "Mobile": 0.92, "Tablet": 1.00}
SOURCE_MULT = {"Organic": 1.00, "Paid": 0.90, "Social": 0.80, "Email": 1.45}

REQUIRED_COLUMNS = [
    "user_id", "experiment_id", "group", "timestamp", "device", "traffic_source",
    "country", "page_views", "session_duration", "bounce", "converted", "revenue",
]


def generate_dataset(n=10000, p_control=0.12, p_treatment=0.16, days=14,
                     experiment_id="EXP-001", seed=None, start_date=None):
    """Create a visitor-level dataset. Metrics are NOT precomputed anywhere."""
    rng = np.random.default_rng(seed)
    if start_date is None:
        start_date = (pd.Timestamp.today().normalize() - pd.Timedelta(days=days))
    start_date = pd.Timestamp(start_date)

    group = rng.choice(["A", "B"], size=n, p=[0.5, 0.5])  # random assignment
    device = rng.choice(DEVICES, size=n, p=DEVICE_P)
    source = rng.choice(SOURCES, size=n, p=SOURCE_P)
    country = rng.choice(COUNTRIES, size=n, p=COUNTRY_P)

    # Timestamps spread across days, weighted toward daytime hours.
    day = rng.integers(0, days, size=n)
    hour = rng.choice(24, size=n, p=_hour_weights())
    ts = (start_date + pd.to_timedelta(day, unit="D")
          + pd.to_timedelta(hour, unit="h")
          + pd.to_timedelta(rng.integers(0, 3600, size=n), unit="s"))

    base = np.where(group == "A", p_control, p_treatment)
    mult = (np.array([DEVICE_MULT[d] for d in device])
            * np.array([SOURCE_MULT[s] for s in source]))
    # Normalise so the overall average stays near the target rates.
    mult = mult / mult.mean()
    p_conv = np.clip(base * mult, 0.001, 0.95)
    converted = (rng.random(n) < p_conv).astype(int)

    # Behaviour correlated with conversion.
    page_views = np.where(converted == 1,
                          rng.poisson(6.0, n) + 2,
                          rng.poisson(2.6, n) + 1)
    session_duration = np.where(converted == 1,
                                rng.gamma(4.0, 60.0, n),
                                rng.gamma(2.0, 45.0, n)).round(1)
    bounce_p = np.where(converted == 1, 0.02, 0.55)
    bounce = ((rng.random(n) < bounce_p) & (page_views <= 2)).astype(int)
    bounce = np.where(converted == 1, 0, bounce)

    revenue = np.where(converted == 1,
                       rng.lognormal(mean=3.6, sigma=0.45, size=n), 0.0).round(2)

    df = pd.DataFrame({
        "user_id": [f"U{100000 + i}" for i in range(n)],
        "experiment_id": experiment_id,
        "group": group,
        "timestamp": ts,
        "device": device,
        "traffic_source": source,
        "country": country,
        "page_views": page_views.astype(int),
        "session_duration": session_duration,
        "bounce": bounce.astype(int),
        "converted": converted,
        "revenue": revenue,
    })
    return df.sort_values("timestamp").reset_index(drop=True)


def _hour_weights():
    w = np.array([1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 4, 3, 2, 1],
                 dtype=float)
    return w / w.sum()
