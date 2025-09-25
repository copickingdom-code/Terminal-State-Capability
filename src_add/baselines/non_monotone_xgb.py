
"""
XGBoost hazard scorer without monotonicity constraints (baseline),
and with monotonicity constraints (for comparison).

We expose thin wrappers around xgboost.XGBClassifier so the caller
can provide feature/label matrices and obtain scores.

Note: XGBoost must be installed in your environment.
"""
from __future__ import annotations
from typing import Optional, Sequence, Dict, Any
import numpy as np

try:
    from xgboost import XGBClassifier
except Exception as e:
    XGBClassifier = None

def _check_xgb():
    if XGBClassifier is None:
        raise ImportError("xgboost is required for this baseline. Please `pip install xgboost`.")

def train_xgb_classifier(X: np.ndarray, y: np.ndarray, monotone: bool = False,
                         monotone_signs: Optional[Sequence[int]] = None,
                         params: Optional[Dict[str, Any]] = None) -> Any:
    _check_xgb()
    if params is None:
        params = dict(
            learning_rate=0.05,
            max_depth=6,
            n_estimators=500,
            subsample=0.8,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="auc",
        )
    if monotone and monotone_signs is None:
        raise ValueError("Provide monotone_signs (list of +1/0/-1 per feature) when monotone=True.")
    if monotone:
        params["monotone_constraints"] = "(" + ",".join(str(int(s)) for s in monotone_signs) + ")"

    clf = XGBClassifier(**params)
    clf.fit(X, y)
    return clf

def predict_proba(model: Any, X: np.ndarray) -> np.ndarray:
    _check_xgb()
    return model.predict_proba(X)[:, 1]
