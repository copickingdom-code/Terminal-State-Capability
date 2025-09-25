
"""
Short sequence head baseline (3-5 slices) using a lightweight MLP
over stacked slice descriptors. No heavy frameworks required;
we use scikit-learn's MLPClassifier.

The idea: for each slice center time t, form a feature by concatenating
features from [t-(K-1)*dt, ..., t] for K=3~5; train to predict hazard within τ.
This may lift mean lead time while keeping compute simple.

Requirements: scikit-learn.
"""
from __future__ import annotations
from typing import List, Tuple, Sequence, Optional
import numpy as np
import pandas as pd

try:
    from sklearn.neural_network import MLPClassifier
except Exception:
    MLPClassifier = None

def _check_sklearn():
    if MLPClassifier is None:
        raise ImportError("scikit-learn is required for seq_head baseline. `pip install scikit-learn`.")

def build_sequence_matrix(df: pd.DataFrame,
                          feature_cols: Sequence[str],
                          label_col: str,
                          K: int = 3,
                          group_cols: Sequence[str] = ("run_id",),
                          time_col: str = "slice_t",
                          dt: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct stacked features by rolling window of length K within each group.
    Rows whose history is incomplete are dropped.
    """
    # ensure sorted
    df = df.sort_values(list(group_cols) + [time_col]).copy()
    # Build rolling windows
    X_list = []
    y_list = []
    # Use run_id grouping
    for _, sub in df.groupby(list(group_cols)):
        if sub.shape[0] < K:
            continue
        feat = sub[list(feature_cols)].values
        lab = sub[label_col].values.astype(int)
        # stack windows
        for i in range(K-1, len(sub)):
            x_stack = feat[i-K+1:i+1].ravel()
            X_list.append(x_stack)
            y_list.append(lab[i])
    X = np.vstack(X_list) if X_list else np.zeros((0, K*len(feature_cols)))
    y = np.asarray(y_list, dtype=int)
    return X, y

def train_seq_head(X: np.ndarray, y: np.ndarray, hidden=(64, 32), max_iter=200) -> any:
    _check_sklearn()
    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam", max_iter=max_iter)
    clf.fit(X, y)
    return clf

def predict_seq_head(model: any, X: np.ndarray) -> np.ndarray:
    _check_sklearn()
    return model.predict_proba(X)[:, 1]
