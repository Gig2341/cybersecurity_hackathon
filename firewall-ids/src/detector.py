"""
Firewall — SecureWatch IDS
============================================================
File    : src/detector.py
Owner   : Member 1 + Member 4
Purpose : Network intrusion detection using Isolation Forest.
          Includes severity classification and alert generation.
============================================================
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import joblib
import os


# ── Severity config ───────────────────────────────────────────
# Thresholds map Isolation Forest decision_function scores to
# human-readable severity levels. Lower score = more anomalous.
SEVERITY_THRESHOLDS = {
    'CRITICAL': -0.25,
    'HIGH':     -0.12,
    'MEDIUM':    0.00,
}

SEVERITY_COLOURS = {
    'CRITICAL': '#C00000',
    'HIGH':     '#ED7D31',
    'MEDIUM':   '#FFC000',
    'LOW':      '#70AD47',
}

SEVERITY_ORDER = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']


def classify_severity(score: float) -> str:
    """
    Convert an Isolation Forest anomaly score into a severity label.
    Decision function output: lower = more anomalous.
    """
    if score   < SEVERITY_THRESHOLDS['CRITICAL']: return 'CRITICAL'
    elif score < SEVERITY_THRESHOLDS['HIGH']:     return 'HIGH'
    elif score < SEVERITY_THRESHOLDS['MEDIUM']:   return 'MEDIUM'
    return 'LOW'


# ══════════════════════════════════════════════════════════════
#  NETWORK INTRUSION DETECTOR
# ══════════════════════════════════════════════════════════════

class NetworkDetector:
    """
    Isolation Forest-based network intrusion detector.

    Trains exclusively on known-benign traffic to learn what
    'normal' looks like, then flags connections that deviate
    significantly from that baseline as potential intrusions.

    This unsupervised approach can detect novel/zero-day attacks
    that signature-based systems would miss entirely.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        """
        Parameters
        ----------
        contamination : expected proportion of anomalies in the data.
                        Set roughly equal to the attack % in your dataset.
        n_estimators  : number of isolation trees (more = more stable).
        random_state  : seed for reproducibility across the whole team.
        """
        self.contamination = contamination
        self.n_estimators  = n_estimators
        self.random_state  = random_state
        self.model         = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted = False

    # ── Training ──────────────────────────────────────────────
    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None):
        """
        Fit the model. When labels are available (y_train), train only
        on benign samples for a cleaner normal baseline — standard
        practice for semi-supervised anomaly detection in security.
        """
        if y_train is not None:
            X_benign = X_train[y_train == 0]
            print(f"[NetworkDetector] Training on {len(X_benign):,} "
                  f"benign samples (of {len(X_train):,} total)")
        else:
            X_benign = X_train
            print(f"[NetworkDetector] Training on {len(X_benign):,} "
                  f"samples (unsupervised — no labels)")

        self.model.fit(X_benign)
        self.is_fitted = True
        print("[NetworkDetector] Training complete ✅")
        return self

    # ── Inference ─────────────────────────────────────────────
    def predict(self, X: np.ndarray):
        """
        Predict anomalies on scaled feature matrix.

        Returns
        -------
        predictions : int array — 1 = attack, 0 = normal
        scores      : float array — lower value = more anomalous
        severities  : str array — CRITICAL / HIGH / MEDIUM / LOW
        """
        if not self.is_fitted:
            raise RuntimeError("Call .fit() before .predict()")

        raw_preds  = self.model.predict(X)           # -1=anomaly, 1=normal
        scores     = self.model.decision_function(X)
        predictions = (raw_preds == -1).astype(int)
        severities  = np.array([classify_severity(s) for s in scores])

        return predictions, scores, severities

    # ── Evaluation ────────────────────────────────────────────
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        """
        Evaluate against ground-truth labels and print a full report.
        Returns a metrics dict for the training summary.
        """
        y_pred, _, _ = self.predict(X)

        print("\n" + "=" * 55)
        print("  SECUREWATCH IDS — EVALUATION REPORT")
        print("=" * 55)
        print(classification_report(
            y_true, y_pred,
            target_names=['Benign', 'Attack'],
        ))
        print("Confusion Matrix:")
        cm = confusion_matrix(y_true, y_pred)
        print(cm)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        print(f"\nFalse Positive Rate : {fpr*100:.2f}%  "
              f"(benign flows wrongly flagged as attacks)")
        print("=" * 55)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', zero_division=0
        )
        return {
            'precision': round(precision, 4),
            'recall':    round(recall, 4),
            'f1':        round(f1, 4),
            'fpr':       round(fpr, 4),
        }

    # ── Persistence ───────────────────────────────────────────
    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"[NetworkDetector] Model saved  → {path}")

    def load(self, path: str):
        self.model     = joblib.load(path)
        self.is_fitted = True
        print(f"[NetworkDetector] Model loaded ← {path}")
        return self


# ── CLI smoke test ────────────────────────────────────────────
if __name__ == '__main__':
    print("Running NetworkDetector smoke test …\n")

    np.random.seed(42)
    n_benign, n_attack = 1000, 80

    X_benign = np.random.normal(loc=0, scale=1,   size=(n_benign, 15))
    X_attack = np.random.normal(loc=4, scale=1.5, size=(n_attack, 15))
    X = np.vstack([X_benign, X_attack])
    y = np.array([0] * n_benign + [1] * n_attack)

    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    # Split 80/20
    split = int(len(X) * 0.8)
    X_train, X_test   = X[:split], X[split:]
    y_train, y_test   = y[:split], y[split:]

    detector = NetworkDetector(contamination=0.07)
    detector.fit(X_train, y_train)
    metrics = detector.evaluate(X_test, y_test)

    print(f"\nMetrics: {metrics}")

    preds, scores, sevs = detector.predict(X_test[:5])
    print(f"\nSample predictions : {preds}")
    print(f"Sample scores      : {scores.round(3)}")
    print(f"Sample severities  : {sevs}")
