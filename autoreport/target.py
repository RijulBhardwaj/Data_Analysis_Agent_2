"""Target-column mode: top drivers (mutual information, permutation importance) + CV baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from threadpoolctl import threadpool_limits

MAX_ROWS = 20_000
MAX_LEVELS = 30


def _encode_features(df: pd.DataFrame, feats: list[str], kinds: dict[str, str]) -> tuple[pd.DataFrame, list[bool]]:
    """Numeric stays numeric (NaN kept); categoricals -> integer codes (top levels + 'other')."""
    X = pd.DataFrame(index=df.index)
    cat_mask = []
    for c in feats:
        if kinds[c] == "numeric":
            X[c] = df[c].astype(float)
            cat_mask.append(False)
        else:
            s = df[c].astype("string")
            top = s.value_counts().head(MAX_LEVELS).index
            s = s.where(s.isin(top), "__other__")
            codes = pd.Categorical(s).codes.astype(float)
            X[c] = np.where(s.isna(), np.nan, codes)
            cat_mask.append(True)
    return X, cat_mask


def analyze_target(*args, **kw) -> dict:
    # Single-threaded BLAS/OpenMP: avoids severe oversubscription slowdowns on small shared containers.
    with threadpool_limits(limits=1):
        return _analyze_target(*args, **kw)


def _analyze_target(df: pd.DataFrame, kinds: dict[str, str], target: str, candidates: list[str], seed: int = 0) -> dict:
    d = df[df[target].notna()]
    if len(d) < 30:
        return {"name": target, "error": "Fewer than 30 rows with a non-missing target; skipping model."}
    if len(d) > MAX_ROWS:
        d = d.sample(MAX_ROWS, random_state=seed)
    tk = kinds[target]
    nun = d[target].nunique()
    classification = tk in ("categorical", "boolean") or (tk == "numeric" and nun <= 10 and (d[target] % 1 == 0).all())
    if nun < 2:
        return {"name": target, "error": "Target is constant; nothing to explain."}
    if classification and nun > 20:
        return {"name": target, "error": f"Target has {nun} classes; pick a target with 20 or fewer classes or a numeric one."}
    feats = [c for c in candidates if c != target]
    if not feats:
        return {"name": target, "error": "No usable feature columns (all excluded as ID/constant/high-cardinality)."}
    X, cat_mask = _encode_features(d, feats, kinds)
    out: dict = {"name": target, "task": "classification" if classification else "regression",
                 "rows_used": int(len(d)), "features": feats}
    if classification:
        y = pd.Series(pd.Categorical(d[target].astype(str)).codes, index=d.index)
        counts = d[target].astype(str).value_counts()
        out["class_balance"] = [{"value": k, "count": int(v), "pct": round(100 * v / len(d), 2)} for k, v in counts.head(10).items()]
    else:
        y = d[target].astype(float)
        out["target_summary"] = {"mean": float(y.mean()), "std": float(y.std()), "min": float(y.min()), "max": float(y.max())}

    # Mutual information (median-imputed numerics; categoricals marked discrete)
    Xi = X.copy()
    for c, is_cat in zip(feats, cat_mask, strict=False):
        Xi[c] = Xi[c].fillna(-1 if is_cat else Xi[c].median())
        if Xi[c].isna().all():
            Xi[c] = 0.0
    mi_fn = mutual_info_classif if classification else mutual_info_regression
    mi = mi_fn(Xi.values, y.values, discrete_features=np.array(cat_mask), random_state=seed)
    out["mutual_information"] = sorted(
        ({"feature": c, "mi": float(v)} for c, v in zip(feats, mi, strict=False)), key=lambda r: -r["mi"])

    # Baseline model: gradient boosting vs. dummy, 5-fold CV
    if classification:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed) if y.value_counts().min() >= 5 else KFold(5, shuffle=True, random_state=seed)
        model = HistGradientBoostingClassifier(categorical_features=cat_mask, random_state=seed, max_iter=100)
        dummy, metric, label = DummyClassifier(strategy="prior"), "balanced_accuracy", "balanced accuracy"
    else:
        cv = KFold(5, shuffle=True, random_state=seed)
        model = HistGradientBoostingRegressor(categorical_features=cat_mask, random_state=seed, max_iter=100)
        dummy, metric, label = DummyRegressor(), "r2", "R2"
    sc = cross_val_score(model, X, y, cv=cv, scoring=metric)
    dsc = cross_val_score(dummy, Xi, y, cv=cv, scoring=metric)
    out["baseline"] = {
        "model": type(model).__name__, "metric": label, "cv_folds": 5,
        "cv_mean": float(sc.mean()), "cv_std": float(sc.std()),
        "dummy_mean": float(dsc.mean()),
        "scored_on": f"5-fold cross-validation on {len(d):,} rows of this dataset",
    }
    if classification:
        acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        out["baseline"]["accuracy_mean"] = float(acc.mean())
        out["baseline"]["majority_class_accuracy"] = float(y.value_counts(normalize=True).max())

    # Permutation importance on a holdout split
    strat = y if classification and y.value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=strat)
    model.fit(Xtr, ytr)
    pi = permutation_importance(model, Xte, yte, n_repeats=5, random_state=seed, scoring=metric)
    out["permutation_importance"] = sorted(
        ({"feature": c, "importance": float(v), "std": float(s)} for c, v, s in zip(feats, pi.importances_mean, pi.importances_std, strict=False)),
        key=lambda r: -r["importance"])
    out["permutation_scored_on"] = f"25% holdout ({len(Xte):,} rows), {label} drop when a feature is shuffled"
    return out
