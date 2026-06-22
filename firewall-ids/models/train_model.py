"""
Firewall — SecureWatch IDS
============================================================
File    : models/train_model.py
Owner   : Member 1
Purpose : Train, evaluate, and save the intrusion detection
          model. Run this ONCE before launching the dashboard.

Usage:
    cd models
    python train_model.py

Outputs:
    models/network_detector.pkl
    models/scaler.pkl
    models/feature_list.pkl
============================================================
"""

import sys
import os
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessor import preprocess_pipeline
from detector import NetworkDetector


# ── Paths — edit RAW_DATA_PATH to match your file ─────────────
RAW_DATA_PATH  = '../data/raw/Wednesday-workingHours.pcap_ISCX.csv'
PROCESSED_PATH = '../data/processed/network_clean.csv'
SCALER_PATH    = '../models/scaler.pkl'
MODEL_PATH     = '../models/network_detector.pkl'
FEATURES_PATH  = '../models/feature_list.pkl'


def main():
    print("\n" + "=" * 60)
    print("   FIREWALL — SecureWatch IDS — Model Training")
    print("=" * 60)

    # Step 1: Preprocess
    print("\n[1/3] Preprocessing …")
    df_clean, X_train, X_test, y_train, y_test, features, scaler = \
        preprocess_pipeline(
            raw_filepath=RAW_DATA_PATH,
            save_processed_path=PROCESSED_PATH,
            save_scaler_path=SCALER_PATH,
        )

    # Step 2: Train
    print("\n[2/3] Training Isolation Forest …")
    attack_rate   = y_train.mean()
    contamination = float(min(max(attack_rate, 0.01), 0.49))

    detector = NetworkDetector(
        contamination=contamination,
        n_estimators=100,
    )
    detector.fit(X_train, y_train)

    # Step 3: Evaluate on held-out test set & save
    print("\n[3/3] Evaluating on test set and saving …")
    metrics = detector.evaluate(X_test, y_test)

    detector.save(MODEL_PATH)
    joblib.dump(features, FEATURES_PATH)
    print(f"[train_model] Feature list saved → {FEATURES_PATH}")

    # Summary
    print("\n" + "=" * 60)
    print("   TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Precision          : {metrics['precision']:.4f}")
    print(f"  Recall             : {metrics['recall']:.4f}")
    print(f"  F1 Score           : {metrics['f1']:.4f}")
    print(f"  False Positive Rate: {metrics['fpr']*100:.2f}%")
    print(f"\n  Model    → {MODEL_PATH}")
    print(f"  Scaler   → {SCALER_PATH}")
    print(f"  Features → {FEATURES_PATH}")
    print("\n  Launch dashboard with: streamlit run dashboard.py ✅\n")


if __name__ == '__main__':
    main()
