#!/usr/bin/env python3
"""
prepare_data.py — corrected, reproducible source-of-truth preprocessing.

Supersedes the exploratory `v1/preprocessing.ipynb`. Reads raw clinical/lifestyle
data, engineers features, builds a label, splits stratified 70/15/15, imputes and
scales **train-only**, computes class weights, and saves artefacts.

UPSTREAM FIXES vs v1/preprocessing.ipynb
----------------------------------------
1. LEAKAGE-FREE ORDERING. Split first; compute imputation medians AND the scaler
   on the training fold only, then apply to val/test. (v1 imputed the whole
   frame before splitting — a minor leak; harmless here since no NaNs occur,
   but wrong in general.)
2. NON-CIRCULAR TARGET OPTION. `--target heart_disease` predicts the OBSERVED
   `Heart_Disease` flag (not a constructed score) and drops it from X. The
   explicit `--target risk` keeps the 3-class `Risk_Level`, but it is a
   deterministic function of retained features (see CIRCULARITY below).
3. LEAKAGE AUDIT. `--drop-leakage-features` removes every feature used to
   construct the label from X; `leakage_audit()` verifies no retained feature
   exactly reconstructs the label.
4. REPRODUCIBLE. Single `random_state`, UTF-8 output, saved `pipeline_meta.json`
   (raw-file SHA-256, row counts, construction features, feature list, medians,
   scaler params, seed, package versions).

CIRCULARITY (read this)
-----------------------
`Risk_Level` (target='risk') is built from `Heart_Disease`, `Diabetes`,
`Smoking_History`, `Exercise`, `Depression`, `BMI_Category` (<- BMI) and
`Alcohol_Consumption`. `Heart_Disease` is dropped from X, but the rest stay.
~99% accuracy on `--target risk` is therefore partly TAUTOLOGICAL. There is no
independently observed outcome in this dataset. For a defensible claim either:
  (a) use `--target heart_disease` (observed, non-circular) — NOTE this emits BINARY
      artifacts (n_classes=2); the consolidated 3-class notebook would need adapting
      (num_class=2, drop class-'2'/High cells). It is not a drop-in for `--target risk`. or
  (b) obtain an independent outcome column (e.g. future cardiovascular event).
`--drop-leakage-features` removes deterministic reconstruction but does NOT make
`Risk_Level` an independent label. See `leakage_audit()` output.

SMOTE NOTE: no SMOTE is applied. Class imbalance (~1.2% High) is handled with
train-only `class_weights`. (v1 docs incorrectly claimed SMOTE was applied; the
baseline TabNet in the consolidated notebook uses in-training ClassificationSMOTE
augmentation, which is separate.)

Requires the RAW dataset `dataset_under_40.csv` (NOT committed in this repo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

RANDOM_STATE = 42

# Features that ARE USED to construct Risk_Level. With --drop-leakage-features
# these are removed from X so the label cannot be trivially reconstructed.
LABEL_CONSTRUCTION_FEATURES = [
    'Heart_Disease', 'Diabetes', 'Smoking_History', 'Exercise',
    'Depression', 'BMI_Category', 'BMI', 'Alcohol_Consumption',
]
# Engineered features built from the above; must also be dropped for a clean audit.
LEAKAGE_DERIVED_FEATURES = [
    'Smoking_Alcohol', 'Risk_Composite', 'HealthyDiet_Lifestyle',
    'Alcohol_FriedPotato', 'Checkup_Exercise', 'Lifestyle_Score',
    'Alcohol_per_Weight', 'BMI_Category', 'Risk_Level',
]

NUMERICAL_COLS = [
    'Height_(cm)', 'Weight_(kg)', 'BMI', 'Alcohol_Consumption',
    'Fruit_Consumption', 'Green_Vegetables_Consumption', 'FriedPotato_Consumption',
    'Checkup_Frequency', 'Lifestyle_Score', 'Healthy_Diet_Score',
    'Smoking_Alcohol', 'Checkup_Exercise', 'Height_to_Weight',
    'Fruit_Vegetables', 'HealthyDiet_Lifestyle', 'Alcohol_FriedPotato',
    'Risk_Composite', 'Alcohol_per_Weight',
]


@dataclass
class PrepResult:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: list[str]
    class_weights: dict
    scaler: StandardScaler
    train_medians: pd.Series
    meta: dict = field(default_factory=dict)


# ----------------------------- target construction -----------------------------
def _num(v) -> float:
    """NaN-safe numeric; unknown -> 0.0."""
    try:
        return 0.0 if pd.isna(v) else float(v)
    except (TypeError, ValueError):
        return 0.0


def assign_risk(row: pd.Series) -> int:
    """3-class cardiovascular risk. NOTE: NOT an independent outcome (see header)."""
    score = 0.0
    score += _num(row['Heart_Disease']) * 3
    score += _num(row['Diabetes']) * 1
    score += _num(row['Smoking_History']) * 1
    score += (1 - _num(row['Exercise'])) * 0.5
    score += _num(row['Depression']) * 0.5
    score += (_num(row['BMI_Category']) >= 2) * 1
    score += (_num(row['Alcohol_Consumption']) > 14) * 1
    if score >= 4:
        return 2  # High
    if score >= 2:
        return 1  # Moderate
    return 0  # Low


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data['BMI_Category'] = pd.cut(
        data['BMI'], bins=[0, 18.5, 24.9, 29.9, np.inf],
        labels=['Underweight', 'Normal weight', 'Overweight', 'Obesity'])
    checkup_mapping = {'Within the past year': 4, 'Within the past 2 years': 2,
                       'Within the past 5 years': 1, '5 or more years ago': 0.2, 'Never': 0}
    data['Checkup_Frequency'] = data['Checkup'].replace(checkup_mapping)
    exercise_mapping = {'Yes': 1, 'No': 0}
    smoking_mapping = {'Yes': 1, 'No': 0}
    data['Lifestyle_Score'] = (data['Exercise'].replace(exercise_mapping)
                               - data['Smoking_History'].replace(smoking_mapping)
                               + data['Fruit_Consumption'] / 10
                               + data['Green_Vegetables_Consumption'] / 10
                               - data['Alcohol_Consumption'] / 10)
    data['Healthy_Diet_Score'] = (data['Fruit_Consumption'] / 10
                                  + data['Green_Vegetables_Consumption'] / 10
                                  - data['FriedPotato_Consumption'] / 10)
    data['Smoking_Alcohol'] = data['Smoking_History'].replace(smoking_mapping) * data['Alcohol_Consumption']
    data['Checkup_Exercise'] = data['Checkup_Frequency'] * data['Exercise'].replace(exercise_mapping)
    data['Height_to_Weight'] = data['Height_(cm)'] / data['Weight_(kg)']
    data['Fruit_Vegetables'] = data['Fruit_Consumption'] * data['Green_Vegetables_Consumption']
    data['HealthyDiet_Lifestyle'] = data['Healthy_Diet_Score'] * data['Lifestyle_Score']
    data['Alcohol_FriedPotato'] = data['Alcohol_Consumption'] * data['FriedPotato_Consumption']
    data['Risk_Composite'] = (data['BMI'] / 25
                              + data['Smoking_History'].replace({'Yes': 1, 'No': 0})
                              - data['Exercise'].replace(exercise_mapping))
    data['Alcohol_per_Weight'] = data['Alcohol_Consumption'] / (data['Weight_(kg)'] + 1)
    return data


def encode(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data['Diabetes'] = data['Diabetes'].map({
        'No': 0, 'No, pre-diabetes or borderline diabetes': 0,
        'Yes, but female told only during pregnancy': 1, 'Yes': 1})
    for col in ['Heart_Disease', 'Skin_Cancer', 'Other_Cancer', 'Depression',
                'Arthritis', 'Smoking_History', 'Exercise']:
        data[col] = data[col].map({'Yes': 1, 'No': 0})
    gen_health = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very Good': 3, 'Excellent': 4}
    data['General_Health'] = data['General_Health'].map(gen_health)
    bmi_cat = {'Underweight': 0, 'Normal weight': 1, 'Overweight': 2, 'Obesity': 3}
    data['BMI_Category'] = data['BMI_Category'].map(bmi_cat).astype('Int64')
    age_map = {
        '18-24': 0, '25-29': 1, '30-34': 2, '35-39': 3, '40-44': 4,
        '45-49': 5, '50-54': 6, '55-59': 7, '60-64': 8, '65-69': 9,
        '70-74': 10, '75-79': 11, '80+': 12,
    }
    data['Age_Category'] = data['Age_Category'].map(age_map)
    data = pd.get_dummies(data, columns=['Sex'])
    data = data.drop(columns=['Checkup'], errors='ignore')
    return data


# ----------------------------- leakage audit -----------------------------------
def leakage_audit(X: pd.DataFrame, y: pd.Series, construction_features: list[str],
                  tol: float = 1e-9) -> dict:
    """Report which construction features remain in X and whether any retained
    feature (or any single-feature threshold) exactly reconstructs the label."""
    remaining = [f for f in construction_features if f in X.columns]
    exact_single_feature = []
    for col in X.columns:
        vals = pd.to_numeric(X[col], errors='coerce')
        if vals.nunique(dropna=True) <= 1:
            continue
        # single feature perfectly separates all classes?
        if len(set(vals.dropna())) >= len(y.unique()):
            try:
                # cannot reconstruct multi-class from one feature unless groups match
                grouped = pd.DataFrame({'x': vals, 'y': y}).dropna().groupby('x')['y'].nunique()
                if (grouped == 1).all():
                    exact_single_feature.append(col)
            except Exception:
                pass
    return {
        'construction_features_remaining_in_X': remaining,
        'any_construction_feature_remaining': bool(remaining),
        'single_feature_perfectly_separates_classes': exact_single_feature,
        'note': ('target is deterministic in construction features unless they are dropped; '
                 'even then it is NOT an independently observed outcome'),
    }


# ----------------------------- main pipeline -----------------------------------
def prepare(
    data_path: str | Path,
    out_dir: str | Path = 'preprocessed',
    target: str = 'heart_disease',                 # 'risk' | 'heart_disease'
    drop_leakage_features: bool = True,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.30,
    val_frac_of_temp: float = 0.50,
    column_map: dict | None = None,
    under_40_only: bool = False,
) -> PrepResult:

    UNDER_40_CATEGORIES = ['18-24', '25-29', '30-34', '35-39']
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    raw_shape = raw.shape
    n_duplicates_removed = int(raw.duplicated().sum())
    raw = raw.drop_duplicates()
    if column_map:
        # compatible-not-exact: rename source columns -> canonical names (extra cols ignored)
        raw = raw.rename(columns={k: v for k, v in column_map.items() if k in raw.columns})

    n_rows_before_age_filter = len(raw)
    if under_40_only and 'Age_Category' in raw.columns:
        # match project scope: keep only under-40 respondents
        raw = raw[raw['Age_Category'].astype(str).str.strip().isin(UNDER_40_CATEGORIES)].copy()
        print(f'under-40 filter: {n_rows_before_age_filter} -> {len(raw)} rows')

    raw_file_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()

    # Ignore extra columns, including precomputed labels, IDs and outcome proxies.
    raw_columns = ['Heart_Disease', 'Diabetes', 'Skin_Cancer', 'Other_Cancer',
                   'Depression', 'Arthritis', 'Smoking_History', 'Exercise',
                   'General_Health', 'BMI', 'Age_Category', 'Sex', 'Checkup',
                   'Height_(cm)', 'Weight_(kg)', 'Alcohol_Consumption',
                   'Fruit_Consumption', 'Green_Vegetables_Consumption', 'FriedPotato_Consumption']
    missing = sorted(set(raw_columns) - set(raw.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    if not raw['Heart_Disease'].isin(['Yes', 'No']).all():
        raise ValueError('Heart_Disease must contain only observed Yes/No labels')
    ignored_columns = sorted(set(raw.columns) - set(raw_columns))
    data = encode(engineer_features(raw[raw_columns]))

    if target == 'heart_disease':
        # NON-CIRCULAR: predict observed Heart_Disease; drop it from X.
        y = data['Heart_Disease'].astype(int)
        drop_cols = ['Heart_Disease']
        construction_features: list[str] = ['Heart_Disease']
        n_classes = 2
    elif target == 'risk':
        data['Risk_Level'] = data.apply(assign_risk, axis=1)
        y = data['Risk_Level'].astype(int)
        drop_cols = ['Heart_Disease', 'Risk_Level']
        construction_features = list(LABEL_CONSTRUCTION_FEATURES)
        n_classes = 3
    else:
        raise ValueError(f"unknown target {target!r}; use 'risk' or 'heart_disease'")

    X = data.drop(columns=[c for c in drop_cols if c in data.columns])
    if drop_leakage_features:
        # Drop everything used to build THIS target. For 'risk' also drop engineered
        # features that embed those construction features. For 'heart_disease' the
        # only leakage source is Heart_Disease itself (already dropped); smoking/
        # alcohol/BMI/etc. are legitimate predictors and are kept.
        if target == 'risk':
            to_drop = construction_features + LEAKAGE_DERIVED_FEATURES
        else:
            to_drop = construction_features
        X = X.drop(columns=[c for c in to_drop if c in X.columns], errors='ignore')

    # numeric cast; any engineered NaN filled AFTER split (train-fitted medians)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    # ---- split FIRST (stratified, seeded), then impute + scale on train only ----
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_frac_of_temp, random_state=random_state, stratify=y_temp)

    num_present = [c for c in NUMERICAL_COLS if c in X_train.columns]
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    train_medians = X_train[num_present].median(numeric_only=True).fillna(0)

    def impute_scale(df, scaler=None, fit=False):
        df = df.copy()
        df[num_present] = df[num_present].fillna(train_medians)
        other = [c for c in df.columns if c not in num_present]
        df[other] = df[other].fillna(0)
        if fit:
            scaler = StandardScaler()
            df[num_present] = scaler.fit_transform(df[num_present])
        else:
            df[num_present] = scaler.transform(df[num_present])
        return df, scaler

    X_train, scaler = impute_scale(X_train, fit=True)
    X_val, _ = impute_scale(X_val, scaler=scaler)
    X_test, _ = impute_scale(X_test, scaler=scaler)

    feature_names = list(X_train.columns)

    classes = np.unique(y_train)
    cw = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = {int(k): float(v) for k, v in zip(classes, cw)}

    audit = leakage_audit(X_train, y_train, construction_features)

    meta = {
        'raw_data_path': str(data_path),
        'raw_file_sha256': raw_file_sha256,
        'raw_shape': list(raw_shape),
        'ignored_input_columns': ignored_columns,
        'preprocessing_version': 2,
        'n_duplicates_removed': n_duplicates_removed,
        'target': target,
        'n_classes': n_classes,
        'drop_leakage_features': drop_leakage_features,
        'label_construction_features': construction_features,
        'feature_names': feature_names,
        'n_features': len(feature_names),
        'n_train': len(X_train), 'n_val': len(X_val), 'n_test': len(X_test),
        'random_state': random_state,
        'train_class_counts': {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        'val_class_counts': {int(k): int(v) for k, v in y_val.value_counts().sort_index().items()},
        'test_class_counts': {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        'class_weights': class_weights,
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'scaled_features': num_present,
        'train_imputation_medians': {k: float(v) for k, v in train_medians.items()},
        'leakage_audit': audit,
        'smote_applied': False,
    }

    res = PrepResult(X_train, X_val, X_test, y_train, y_val, y_test,
                     feature_names, class_weights, scaler, train_medians, meta)

    # ---- persist (UTF-8, seeded) ----
    joblib.dump(scaler, out_dir / 'scaler.pkl')
    joblib.dump(feature_names, out_dir / 'feature_names.pkl')
    joblib.dump(class_weights, out_dir / 'class_weights.pkl')
    X_train.to_csv(out_dir / 'X_train.csv', index=False, encoding='utf-8')
    X_val.to_csv(out_dir / 'X_val.csv', index=False, encoding='utf-8')
    X_test.to_csv(out_dir / 'X_test.csv', index=False, encoding='utf-8')
    y_train.to_csv(out_dir / 'y_train.csv', index=False, encoding='utf-8')
    y_test.to_csv(out_dir / 'y_test.csv', index=False, encoding='utf-8')
    y_val.to_csv(out_dir / 'y_val.csv', index=False, encoding='utf-8')
    (out_dir / 'pipeline_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data_path', help='raw CSV, e.g. dataset_under_40.csv (NOT committed)')
    p.add_argument('--out-dir', default='preprocessed')
    p.add_argument('--target', choices=['risk', 'heart_disease'], default='heart_disease')
    p.add_argument('--no-drop-leakage-features', action='store_true')
    p.add_argument('--random-state', type=int, default=RANDOM_STATE)
    p.add_argument('--under-40', action='store_true',
                   help='filter to Age_Category in 18-24/25-29/30-34/35-39 (under 40)')
    p.add_argument('--map', default=None,
                   help='JSON object mapping source column names -> canonical names '
                        '(compatible-not-exact; extra columns ignored; category strings '
                        'must match maps in `encode`)')
    args = p.parse_args(argv)

    column_map = json.loads(args.map) if args.map else None
    res = prepare(args.data_path, args.out_dir, target=args.target,
                  drop_leakage_features=not args.no_drop_leakage_features,
                  random_state=args.random_state, column_map=column_map,
                  under_40_only=args.under_40)
    print(json.dumps(res.meta, indent=2))
    print(f"\nSaved artefacts to {args.out_dir}/")
    print("leakage_audit:", json.dumps(res.meta['leakage_audit'], indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
