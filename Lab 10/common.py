"""Shared load/split for Lab 10 (same split as the manual)."""

from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_split():
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


def model():
    return LogisticRegression(max_iter=5000)
