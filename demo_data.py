"""Synthetic AI4I-2020-style sensor data, used ONLY to build a demo model when
the real train.csv is not available. Failure labels follow the documented
physical rules (HDF / PWF / OSF / TWF / RNF), so predictions are plausible,
but this is NOT the real Tata Steel data."""
import numpy as np
import pandas as pd


def make_demo_data(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    typ = rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])
    air = rng.normal(300, 2, n)
    proc = air + 10.5 + rng.normal(0, 1, n)
    rpm = 1200 + rng.gamma(2.0, 150, n)
    torque = np.clip(rng.normal(40, 6.5, n) + (1500 - rpm) * 0.01, 3, 80)
    wear = rng.integers(0, 250, n).astype(float)
    power = torque * rpm * 2 * np.pi / 60
    limit = pd.Series(typ).map({"L": 11000, "M": 12000, "H": 13000}).values
    hdf = ((proc - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = wear * torque > limit
    twf = (wear >= 200) & (rng.random(n) < 0.08)
    rnf = rng.random(n) < 0.001
    fail = (hdf | pwf | osf | twf | rnf).astype(int)
    return pd.DataFrame({
        "id": np.arange(n), "Product ID": [f"{t}{i}" for i, t in enumerate(typ)],
        "Type": typ, "Air temperature [K]": air, "Process temperature [K]": proc,
        "Rotational speed [rpm]": rpm.astype(int), "Torque [Nm]": torque,
        "Tool wear [min]": wear, "Machine failure": fail,
        "TWF": twf.astype(int), "HDF": hdf.astype(int), "PWF": pwf.astype(int),
        "OSF": osf.astype(int), "RNF": rnf.astype(int),
    })
