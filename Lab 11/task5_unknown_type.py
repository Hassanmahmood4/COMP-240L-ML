"""
Lab 11 Task 5:
Extend check_machine so that it also rejects an unknown machine type.
"""

import pandas as pd

from common import KNOWN_TYPES, best_threshold, cv_probs, split_xy, tuned_gb

LIMITS = {
    "age_years": (0, 40),
    "hours_since_service": (0, 10000),
    "load_pct": (0, 100),
    "temperature_c": (0, 200),
    "vibration_mm_s": (0, 50),
}


def check_machine(model, threshold, columns, **reading):
    missing = [c for c in columns if c not in reading]
    if missing:
        return f"REJECTED: missing {missing}"
    if reading["machine_type"] not in KNOWN_TYPES:
        return f"REJECTED: unknown machine_type {reading['machine_type']!r}"
    for col, (low, high) in LIMITS.items():
        if not low <= reading[col] <= high:
            return f"REJECTED: {col} = {reading[col]} is outside {low} to {high}"
    p = model.predict_proba(pd.DataFrame([reading]))[0, 1]
    action = "INSPECT NOW" if p >= threshold else "keep running"
    return f"failure probability {p:.1%} -> {action}"


def main():
    X_train, _, y_train, _ = split_xy()
    best = tuned_gb()
    threshold, _ = best_threshold(y_train, cv_probs())
    columns = list(X_train.columns)

    known = dict(
        machine_type="Pump",
        age_years=2,
        hours_since_service=200,
        load_pct=65,
        temperature_c=64,
        vibration_mm_s=1.8,
    )
    unknown = dict(known, machine_type="Turbine")

    print("=== Task 5: reject unknown machine type ===")
    print("Known pump   :", check_machine(best, threshold, columns, **known))
    print("Unknown type :", check_machine(best, threshold, columns, **unknown))
    print("Comment: Turbine is rejected before the model scores it.")


if __name__ == "__main__":
    main()
