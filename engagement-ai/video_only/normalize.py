"""Train-only feature normalization with NaN/Inf/zero-variance handling."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


class TrainOnlyNormalizer:
    def __init__(self, columns: List[str]):
        self.columns = list(columns)
        self.medians: Dict[str, float] = {}
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> "TrainOnlyNormalizer":
        for col in self.columns:
            vals = pd.to_numeric(train_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(vals.median()) if vals.notna().any() else 0.0
            if not np.isfinite(med):
                med = 0.0
            filled = vals.fillna(med)
            mu = float(filled.mean())
            sd = float(filled.std(ddof=0))
            if not np.isfinite(sd) or sd < 1e-8:
                sd = 1.0
            self.medians[col] = med
            self.means[col] = mu
            self.stds[col] = sd
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in self.columns:
            vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            filled = vals.fillna(self.medians[col]).to_numpy(dtype=np.float64)
            z = (filled - self.means[col]) / self.stds[col]
            z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            cols.append(z.reshape(-1, 1))
        return np.hstack(cols).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "medians": self.medians,
            "means": self.means,
            "stds": self.stds,
            "fit_on": "train_participants_only",
        }
