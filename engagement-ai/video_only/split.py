"""Participant-level split with leakage checks."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def participant_split(
    participant_ids: Sequence[str],
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Dict[str, List[str]]:
    ids = sorted(set(str(p) for p in participant_ids))
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ids))
    shuffled = [ids[i] for i in order]

    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    # Remainder goes to test so fractions sum to 100% of participants.
    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    if not test and n >= 3:
        test = [val.pop()] if val else [train.pop()]
    if not val and n >= 3:
        val = [train.pop()]

    sets = {
        "train": sorted(train),
        "validation": sorted(val),
        "test": sorted(test),
    }
    verify_disjoint(sets)
    return sets


def verify_disjoint(sets: Dict[str, List[str]]) -> None:
    train, val, test = set(sets["train"]), set(sets["validation"]), set(sets["test"])
    assert train.isdisjoint(val), f"Leakage train∩val={train & val}"
    assert train.isdisjoint(test), f"Leakage train∩test={train & test}"
    assert val.isdisjoint(test), f"Leakage val∩test={val & test}"


def assign_split(df: pd.DataFrame, sets: Dict[str, List[str]]) -> pd.DataFrame:
    mapping = {}
    for name, ids in sets.items():
        for pid in ids:
            mapping[pid] = name
    out = df.copy()
    out["split"] = out["participant_id"].map(mapping)
    if out["split"].isna().any():
        missing = out.loc[out["split"].isna(), "participant_id"].unique().tolist()
        raise ValueError(f"Participants missing from split: {missing[:10]}")
    return out


def print_split_report(sets: Dict[str, List[str]]) -> dict:
    train, val, test = set(sets["train"]), set(sets["validation"]), set(sets["test"])
    report = {
        "train_participants": sets["train"],
        "validation_participants": sets["validation"],
        "test_participants": sets["test"],
        "n_train": len(train),
        "n_validation": len(val),
        "n_test": len(test),
        "intersections": {
            "train_val": sorted(train & val),
            "train_test": sorted(train & test),
            "val_test": sorted(val & test),
        },
        "intersections_empty": (not (train & val) and not (train & test) and not (val & test)),
    }
    print("Train participants:", sets["train"])
    print("Validation participants:", sets["validation"])
    print("Test participants:", sets["test"])
    print("Intersections empty:", report["intersections_empty"])
    return report
