"""
Firewall — SecureWatch IDS
============================================================
File    : src/preprocessor.py
Owner   : Member 2
Purpose : Loads and cleans CICIDS2017 network traffic CSVs
          ready for the Isolation Forest intrusion detector.

Key CICIDS2017 quirks handled:
  - Column names have leading/trailing whitespace
  - Flow Bytes/s and Packets/s contain inf from division
  - Some rows contain NaN values
  - Labels are strings — encoded to binary (0=benign, 1=attack)
============================================================
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib


# ── Feature columns ───────────────────────────────────────────
# 15 discriminative flow-level features present in every
# CICIDS2017 day-file (CICFlowMeter output).
FEATURE_COLUMNS = [
    'Flow Duration',
    'Total Fwd Packets',
    'Total Backward Packets',
    'Flow Bytes/s',
    'Flow Packets/s',
    'Fwd Packet Length Mean',
    'Bwd Packet Length Mean',
    'Flow IAT Mean',
    'Fwd IAT Mean',
    'SYN Flag Count',
    'RST Flag Count',
    'PSH Flag Count',
    'ACK Flag Count',
    'Average Packet Size',
    'Avg Fwd Segment Size',
]


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load a CICIDS CSV and strip whitespace from column names.
    This is a well-known quirk of the dataset — without stripping,
    every column lookup raises a KeyError.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n❌ Dataset not found: '{filepath}'\n"
            "Download MachineLearningCSV.zip from:\n"
            "  https://www.unb.ca/cic/datasets/ids-2017.html\n"
            "Extract and place a day-file in data/raw/\n"
            "Recommended: Wednesday-workingHours.pcap_ISCX.csv"
        )

    df = pd.read_csv(filepath, low_memory=False)
    df.columns = df.columns.str.strip()

    print(f"[preprocessor] Loaded {len(df):,} rows from {os.path.basename(filepath)}")
    if 'Label' in df.columns:
        print(f"[preprocessor] Label counts:\n"
              f"{df['Label'].value_counts().to_string()}\n")

    return df


def clean_data(df: pd.DataFrame):
    """
    Cleaning pipeline:
      1. Drop rows with no Label
      2. Encode binary target: 0=BENIGN, 1=any attack
      3. Keep only the 15 modelling features + label cols
      4. Replace inf/-inf (common in ratio-based flow features)
      5. Median-impute remaining NaN values
    """
    df = df.copy()

    if 'Label' not in df.columns:
        raise ValueError("Expected a 'Label' column — check column names in your CSV.")

    df.dropna(subset=['Label'], inplace=True)

    df['is_attack'] = df['Label'].apply(
        lambda x: 0 if str(x).strip().upper() == 'BENIGN' else 1
    )

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        print(f"[preprocessor] ⚠️  Missing columns: {missing}")

    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    df = df[feature_cols + ['Label', 'is_attack']].copy()

    # Replace infinity values from flow ratio features
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Median imputation per column
    for col in feature_cols:
        if df[col].isna().any():
            df[col].fillna(df[col].median(), inplace=True)

    attack_pct = df['is_attack'].mean() * 100
    print(f"[preprocessor] Cleaned: {len(df):,} rows | "
          f"{df['is_attack'].sum():,} attacks ({attack_pct:.1f}%)")

    return df, feature_cols


def scale_features(
    df: pd.DataFrame,
    feature_cols: list,
    scaler: StandardScaler = None,
    fit: bool = True,
):
    """
    StandardScaler normalisation.
    Pass fit=False with a pre-fitted scaler to transform new data
    consistently with the training distribution.
    """
    if scaler is None:
        scaler = StandardScaler()

    X = df[feature_cols].values
    X_scaled = scaler.fit_transform(X) if fit else scaler.transform(X)
    return X_scaled, scaler


def split_data(X_scaled, y, test_size=0.2, random_state=42):
    """
    Stratified train/test split preserving the attack/benign ratio.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"[preprocessor] Train: {len(X_train):,} rows | "
          f"Test: {len(X_test):,} rows")
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(
    raw_filepath: str,
    save_processed_path: str = None,
    save_scaler_path: str = None,
):
    """
    Full pipeline: load → clean → scale → split.

    Returns
    -------
    df_clean    : cleaned DataFrame (with Label + is_attack cols)
    X_train     : scaled training features
    X_test      : scaled test features
    y_train     : training labels
    y_test      : test labels
    feature_cols: list of feature column names used
    scaler      : fitted StandardScaler
    """
    df_raw              = load_raw_data(raw_filepath)
    df_clean, feat_cols = clean_data(df_raw)
    X_scaled, scaler    = scale_features(df_clean, feat_cols, fit=True)
    y                   = df_clean['is_attack'].values

    X_train, X_test, y_train, y_test = split_data(X_scaled, y)

    if save_processed_path:
        os.makedirs(os.path.dirname(save_processed_path), exist_ok=True)
        df_clean.to_csv(save_processed_path, index=False)
        print(f"[preprocessor] Saved cleaned CSV → {save_processed_path}")

    if save_scaler_path:
        os.makedirs(os.path.dirname(save_scaler_path), exist_ok=True)
        joblib.dump(scaler, save_scaler_path)
        print(f"[preprocessor] Saved scaler    → {save_scaler_path}")

    return df_clean, X_train, X_test, y_train, y_test, feat_cols, scaler


# ── CLI entry ─────────────────────────────────────────────────
if __name__ == '__main__':
    RAW = '../data/raw/Wednesday-workingHours.pcap_ISCX.csv'
    df, X_tr, X_te, y_tr, y_te, feats, sc = preprocess_pipeline(
        raw_filepath=RAW,
        save_processed_path='../data/processed/network_clean.csv',
        save_scaler_path='../models/scaler.pkl',
    )
    print(f"\nFeatures used: {feats}")
    print(f"X_train shape: {X_tr.shape} | X_test shape: {X_te.shape}")
