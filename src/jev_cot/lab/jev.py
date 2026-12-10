"""
jev_cot.lab.jev
===============
JEV v2: a compact gradient-boosted gate with isotonic calibration and exact
TreeSHAP explanations (XGBoost ``pred_contribs``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from jev_cot.lab.env import ACTIONS, FEATURES

SIZE_PARAMS: dict[str, dict[str, Any]] = {
    "S": {"n_estimators": 25, "max_depth": 2, "learning_rate": 0.3},
    "M": {"n_estimators": 80, "max_depth": 4, "learning_rate": 0.15},
    "L": {"n_estimators": 220, "max_depth": 6, "learning_rate": 0.08},
}


class LabJEV:
    """A trainable, calibratable, explainable next-action classifier."""

    def __init__(
        self, size: str = "M", features: tuple[str, ...] = FEATURES, seed: int = 42
    ) -> None:
        if size not in SIZE_PARAMS:
            raise ValueError(f"unknown size {size!r}")
        self.size = size
        self.features = tuple(features)
        self.seed = seed
        self.classes: tuple[str, ...] = ()
        self.clf: Any = None
        self.calibrator: Any = None  # fitted isotonic model, if that method won
        self.temperature: float | None = None  # fitted temperature, if that method won
        self.calibration_method: str = "none"
        self.calibration_selection: dict[str, Any] = {}

    # ── Training ────────────────────────────────────────────────────────────
    def _matrix(self, rows: list[dict[str, float]]) -> np.ndarray:
        return np.array([[r[f] for f in self.features] for r in rows], dtype=np.float32)

    def fit(self, rows: list[dict[str, float]], labels: list[str]) -> LabJEV:
        import xgboost as xgb

        self.classes = tuple(a for a in ACTIONS if a in set(labels))
        y = np.array([self.classes.index(lab) for lab in labels])
        p = SIZE_PARAMS[self.size]
        self.clf = xgb.XGBClassifier(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            objective="multi:softprob",
            num_class=len(self.classes),
            eval_metric="mlogloss",
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=self.seed,
            n_jobs=1,
            tree_method="hist",
        )
        self.clf.fit(self._matrix(rows), y)
        self.calibrator = None
        self.temperature = None
        self.calibration_method = "none"
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        # inplace_predict skips the sklearn wrapper: ~10x faster for single rows.
        return np.asarray(self.clf.get_booster().inplace_predict(X)).reshape(len(X), -1)

    @staticmethod
    def _temper(p: np.ndarray, T: float) -> np.ndarray:
        logit = np.log(np.clip(p, 1e-12, 1.0)) / T
        logit -= logit.max(axis=1, keepdims=True)
        e = np.exp(logit)
        return np.asarray(e / e.sum(axis=1, keepdims=True))

    def calibrate(self, rows: list[dict[str, float]], labels: list[str]) -> LabJEV:
        """
        Calibrate on a held-out split (companies never seen in training).

        Two candidates are fitted with 2-fold cross-fitting on that split:
        temperature scaling (1 parameter) and isotonic regression (per-class,
        non-parametric). The one with lower out-of-fold NLL wins and is then
        refitted on the whole split. The test split is never consulted.
        """
        from scipy.optimize import minimize_scalar
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.frozen import FrozenEstimator

        keep = [i for i, lab in enumerate(labels) if lab in self.classes]
        X = self._matrix([rows[i] for i in keep])
        y = np.array([self.classes.index(labels[i]) for i in keep])
        raw = self._raw(X)

        def nll(p: np.ndarray, yy: np.ndarray) -> float:
            return float(-np.mean(np.log(np.clip(p[np.arange(len(yy)), yy], 1e-9, 1))))

        def fit_temperature(p: np.ndarray, yy: np.ndarray) -> float:
            res = minimize_scalar(
                lambda t: nll(self._temper(p, t), yy), bounds=(0.05, 10.0), method="bounded"
            )
            return float(res.x)

        def fit_iso(XX: np.ndarray, yy: np.ndarray) -> Any:
            return CalibratedClassifierCV(FrozenEstimator(self.clf), method="isotonic").fit(XX, yy)

        rng = np.random.default_rng(self.seed)
        fold = rng.integers(0, 2, size=len(y))
        oof: dict[str, list[Any]] = {"none": [], "temperature": [], "isotonic": []}
        for k in (0, 1):
            tr, te = fold != k, fold == k
            if tr.sum() < 20 or te.sum() < 20:
                continue
            oof["none"].append(nll(raw[te], y[te]))
            oof["temperature"].append(
                nll(self._temper(raw[te], fit_temperature(raw[tr], y[tr])), y[te])
            )  # noqa: E501
            try:
                iso = fit_iso(X[tr], y[tr])
                oof["isotonic"].append(nll(np.asarray(iso.predict_proba(X[te])), y[te]))
            except ValueError:
                oof["isotonic"].append(float("inf"))
        scores = {m: float(np.mean(v)) if v else float("inf") for m, v in oof.items()}
        best = min(scores, key=lambda m: scores[m])
        self.calibration_selection = {"oof_nll": scores, "chosen": best, "n_states": int(len(y))}
        self.calibration_method = best
        self.calibrator, self.temperature = None, None
        if best == "temperature":
            self.temperature = fit_temperature(raw, y)
            self.calibration_selection["temperature"] = self.temperature
        elif best == "isotonic":
            self.calibrator = fit_iso(X, y)
        return self

    # ── Inference ───────────────────────────────────────────────────────────
    def predict_proba_matrix(self, X: np.ndarray, *, calibrated: bool = True) -> np.ndarray:
        if calibrated and self.calibrator is not None:
            return np.asarray(self.calibrator.predict_proba(X))
        raw = self._raw(X)
        if calibrated and self.temperature is not None:
            return self._temper(raw, self.temperature)
        return raw

    def predict_proba_rows(
        self, rows: list[dict[str, float]], *, calibrated: bool = True
    ) -> np.ndarray:
        return self.predict_proba_matrix(self._matrix(rows), calibrated=calibrated)

    def decide(self, feats: dict[str, float]) -> tuple[str, float, dict[str, float], float]:
        """Return (action, confidence, probs, measured_ms) for one state."""
        t0 = time.perf_counter()
        proba = self.predict_proba_matrix(self._matrix([feats]))[0]
        ms = (time.perf_counter() - t0) * 1000.0
        idx = int(np.argmax(proba))
        probs = {c: round(float(p), 5) for c, p in zip(self.classes, proba, strict=True)}
        return self.classes[idx], float(proba[idx]), probs, ms

    # ── Explainability ──────────────────────────────────────────────────────
    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Exact TreeSHAP values, shape (n, n_classes, n_features + 1); last column = bias."""
        import xgboost as xgb

        booster = self.clf.get_booster()
        contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True)
        contrib = np.asarray(contrib)
        if contrib.ndim == 2:  # single-class edge case
            contrib = contrib[:, None, :]
        return contrib

    def explain(self, feats: dict[str, float], action: str, top: int = 6) -> list[dict[str, Any]]:
        """Top features pushing JEV toward *action* for this state (log-odds units)."""
        if action not in self.classes:
            return []
        c = self.contributions(self._matrix([feats]))[0, self.classes.index(action)]
        items: list[dict[str, Any]] = [
            {"feature": f, "value": float(feats[f]), "contribution": round(float(v), 4)}
            for f, v in zip(self.features, c[:-1], strict=True)
        ]
        items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return items[:top]

    def global_importance(self, rows: list[dict[str, float]]) -> dict[str, Any]:
        """Mean |SHAP| per feature, overall and per action class."""
        X = self._matrix(rows)
        contrib = self.contributions(X)[:, :, :-1]  # (n, k, f)
        per_class = {
            cls: {
                f: round(float(np.mean(np.abs(contrib[:, k, j]))), 5)
                for j, f in enumerate(self.features)
            }
            for k, cls in enumerate(self.classes)
        }
        overall = {
            f: round(float(np.mean(np.abs(contrib[:, :, j]))), 5)
            for j, f in enumerate(self.features)
        }
        return {"overall": overall, "per_class": per_class}

    def n_leaves(self) -> int:
        return sum(t.count("leaf") for t in self.clf.get_booster().get_dump())

    def n_trees(self) -> int:
        return len(self.clf.get_booster().get_dump())

    # ── Persistence ─────────────────────────────────────────────────────────
    def save(self, path: Path) -> None:
        import joblib

        path.mkdir(parents=True, exist_ok=True)
        self.clf.save_model(str(path / "booster.json"))
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "size": self.size,
                    "features": list(self.features),
                    "classes": list(self.classes),
                    "seed": self.seed,
                    "calibrated": self.calibrator is not None,
                    "calibration_method": self.calibration_method,
                    "temperature": self.temperature,
                    "calibration_selection": self.calibration_selection,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        stale = path / "calibrator.pkl"
        if self.calibrator is not None:
            joblib.dump(self.calibrator, stale)
        elif stale.exists():
            stale.unlink()  # a previous isotonic run must not linger beside a temperature model

    @classmethod
    def load(cls, path: Path) -> LabJEV:
        import joblib
        import xgboost as xgb

        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        m = cls(size=meta["size"], features=tuple(meta["features"]), seed=meta["seed"])
        m.classes = tuple(meta["classes"])
        m.clf = xgb.XGBClassifier()
        m.clf.load_model(str(path / "booster.json"))
        if meta.get("calibrated") and (path / "calibrator.pkl").exists():
            m.calibrator = joblib.load(path / "calibrator.pkl")
        m.temperature = meta.get("temperature")
        m.calibration_method = meta.get("calibration_method", "none")
        m.calibration_selection = meta.get("calibration_selection", {})
        return m
