"""Tests for prepare_data.py using synthetic data. No raw dataset required."""
import json
import numpy as np
import pandas as pd
import pytest

import prepare_data as pp

AGE_CATS = ['18-24', '25-29', '30-34', '35-39', '40-44']


def make_synthetic(n=400, seed=0, with_nan=False):
    rng = np.random.default_rng(seed)
    n = n
    df = pd.DataFrame({
        'Heart_Disease': rng.choice(['Yes', 'No'], n, p=[0.2, 0.8]),
        'Diabetes': rng.choice(['No', 'Yes', 'No, pre-diabetes or borderline diabetes'], n, p=[0.7, 0.2, 0.1]),
        'Skin_Cancer': rng.choice(['Yes', 'No'], n, p=[0.1, 0.9]),
        'Other_Cancer': rng.choice(['Yes', 'No'], n, p=[0.1, 0.9]),
        'Depression': rng.choice(['Yes', 'No'], n, p=[0.15, 0.85]),
        'Arthritis': rng.choice(['Yes', 'No'], n, p=[0.2, 0.8]),
        'Smoking_History': rng.choice(['Yes', 'No'], n, p=[0.3, 0.7]),
        'Exercise': rng.choice(['Yes', 'No'], n, p=[0.6, 0.4]),
        'General_Health': rng.choice(['Poor', 'Fair', 'Good', 'Very Good', 'Excellent'], n),
        'BMI': rng.normal(27, 5, n).round(1),
        'Age_Category': rng.choice(AGE_CATS, n),
        'Sex': rng.choice(['Male', 'Female'], n),
        'Checkup': rng.choice(['Within the past year', 'Within the past 2 years', 'Never'], n),
        'Height_(cm)': rng.normal(170, 10, n).round(1),
        'Weight_(kg)': rng.normal(78, 15, n).round(1),
        'Alcohol_Consumption': rng.integers(0, 30, n).astype(float),
        'Fruit_Consumption': rng.integers(0, 30, n).astype(float),
        'Green_Vegetables_Consumption': rng.integers(0, 30, n).astype(float),
        'FriedPotato_Consumption': rng.integers(0, 30, n).astype(float),
    })
    if with_nan:
        df.loc[df.sample(frac=0.05, random_state=1).index, 'BMI'] = np.nan
        df.loc[df.sample(frac=0.05, random_state=2).index, 'Weight_(kg)'] = np.nan
    return df


def test_assign_risk_is_deterministic_threshold():
    base = dict(Heart_Disease=0, Diabetes=0, Smoking_History=0, Exercise=1,
                Depression=0, BMI_Category=0, Alcohol_Consumption=0)
    assert pp.assign_risk(pd.Series(base)) == 0
    hd = dict(base, Heart_Disease=1)  # +3 -> moderate
    assert pp.assign_risk(pd.Series(hd)) == 1
    high = dict(base, Heart_Disease=1, Diabetes=1)  # +3 +1 -> high
    assert pp.assign_risk(pd.Series(high)) == 2
    high_no_hd = dict(base, Diabetes=1, Smoking_History=1, Depression=1, BMI_Category=3, Exercise=0, Alcohol_Consumption=99)
    assert pp.assign_risk(pd.Series(high_no_hd)) == 2  # high WITHOUT Heart_Disease
    print('high without Heart_Disease is possible ->', pp.assign_risk(pd.Series(high_no_hd)))


def test_split_is_stratified_and_no_smote(tmp_path):
    df = make_synthetic(400)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='heart_disease', drop_leakage_features=True)
    total = len(res.X_train) + len(res.X_val) + len(res.X_test)
    assert total == 400  # nothing added (no SMOTE) and no dedup collisions
    m = res.meta
    assert m['smote_applied'] is False
    # stratified: class balance roughly preserved across splits
    tr = m['train_class_counts']; te = m['test_class_counts']
    assert 0 in tr and 1 in tr and 0 in te and 1 in te
    # NOT balanced to 50/50 in training (no SMOTE)
    assert tr[1] < tr[0]


def test_no_scaling_leakage_train_only(tmp_path):
    df = make_synthetic(400, seed=3)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='heart_disease', drop_leakage_features=True)
    sc = res.scaler
    assert sc.mean_.shape[0] == len(sc.scale_) > 0
    # scaler fit on train only: train scaled columns have ~mean 0; test generally not exactly 0
    num = [c for c in sc.get_feature_names_out()] if hasattr(sc, 'get_feature_names_out') else None
    # train mean ~0 for scaled cols (re-derive scaled feature names from meta)
    scaled = res.meta['scaled_features']
    assert len(scaled) > 0
    # a scaled numeric column on train has mean ~0
    col = scaled[0]
    assert abs(res.X_train[col].mean()) < 1e-6
    # test mean is not guaranteed 0 (would indicate fitting on test)
    print('test mean of', col, res.X_test[col].mean())


def test_imputation_train_only_no_nan(tmp_path):
    df = make_synthetic(400, seed=4, with_nan=True)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='heart_disease', drop_leakage_features=True)
    for split in [res.X_train, res.X_val, res.X_test]:
        assert not split.isna().any().any()
    assert len(res.train_medians) > 0  # medians learned on train


def test_heart_disease_target_is_observed_and_dropped(tmp_path):
    df = make_synthetic(400, seed=5)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='heart_disease', drop_leakage_features=True)
    assert set(res.y_train.unique()) <= {0, 1}
    assert res.meta['n_classes'] == 2
    assert 'Heart_Disease' not in res.feature_names          # dropped from X
    assert 'Risk_Level' not in res.feature_names
    # y reconstructs exactly the observed flag counts
    assert res.meta['train_class_counts'][1] + res.meta['val_class_counts'][1] + res.meta['test_class_counts'][1] == int((df['Heart_Disease'] == 'Yes').sum())


def test_risk_target_drop_leakage_removes_construction_features(tmp_path):
    df = make_synthetic(400, seed=6)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='risk', drop_leakage_features=True)
    assert res.meta['n_classes'] == 3
    for f in ['Heart_Disease', 'Diabetes', 'Smoking_History', 'Exercise', 'Depression', 'BMI', 'Alcohol_Consumption', 'BMI_Category', 'Risk_Level']:
        assert f not in res.feature_names, f
    audit = res.meta['leakage_audit']
    assert audit['any_construction_feature_remaining'] is False
    print('audit:', audit)


def test_risk_target_without_drop_keeps_features_and_flags_circularity(tmp_path):
    df = make_synthetic(400, seed=7)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='risk', drop_leakage_features=False)
    audit = res.meta['leakage_audit']
    assert audit['any_construction_feature_remaining'] is True
    assert 'Diabetes' in audit['construction_features_remaining_in_X']
    print('circularity audit when not dropping:', audit)


def test_under_40_filter(tmp_path):
    df = make_synthetic(200, seed=9)
    # force half to under-40 ages, half to older
    df.loc[df.sample(frac=0.5, random_state=1).index, 'Age_Category'] = '30-34'
    df.loc[df['Age_Category'].isin(AGE_CATS) == False, 'Age_Category'] = '50-54'
    n_under40 = int(df['Age_Category'].isin(['18-24', '25-29', '30-34', '35-39']).sum())
    assert n_under40 < len(df)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='heart_disease', under_40_only=True)
    total = len(res.X_train) + len(res.X_val) + len(res.X_test)
    assert total == n_under40, (total, n_under40)   # only under-40 kept


def test_compatible_column_mapping(tmp_path):
    df = make_synthetic(200, seed=10).rename(columns={
        'BMI': 'body_mass_index', 'Smoking_History': 'smokes', 'Heart_Disease': 'CVD',
        'Sex': 'gender', 'Checkup': 'last_checkup'})
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    res = pp.prepare(csv, tmp_path / 'out', target='heart_disease',
                     column_map={'body_mass_index': 'BMI', 'smokes': 'Smoking_History',
                                 'CVD': 'Heart_Disease', 'gender': 'Sex', 'last_checkup': 'Checkup'})
    assert len(res.X_train) + len(res.X_val) + len(res.X_test) > 0
    assert 'Heart_Disease' not in res.feature_names


def test_reproducible_and_meta_saved(tmp_path):
    df = make_synthetic(400, seed=8)
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    a = pp.prepare(csv, tmp_path / 'a', target='heart_disease', random_state=42)
    b = pp.prepare(csv, tmp_path / 'b', target='heart_disease', random_state=42)
    pd.testing.assert_frame_equal(a.X_train.reset_index(drop=True), b.X_train.reset_index(drop=True))
    meta_path = tmp_path / 'a' / 'pipeline_meta.json'
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    assert meta['random_state'] == 42
    assert meta['raw_file_sha256']
    assert meta['smote_applied'] is False
    assert meta['n_features'] == len(meta['feature_names'])
    assert (tmp_path / 'a' / 'scaler.pkl').exists()


def test_extra_labels_ignored_and_smoking_penalized(tmp_path):
    df = make_synthetic(400)
    df['Risk_Level'] = (df['Heart_Disease'] == 'Yes').astype(int)
    df['patient_id'] = np.arange(len(df))
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    result = pp.prepare(csv, tmp_path / 'out', target='heart_disease')
    assert 'Risk_Level' not in result.feature_names
    assert 'patient_id' not in result.feature_names
    pair = df.iloc[:1].copy()
    pair['Smoking_History'] = 'No'
    nonsmoker = pp.engineer_features(pair)['Lifestyle_Score'].iloc[0]
    pair['Smoking_History'] = 'Yes'
    assert pp.engineer_features(pair)['Lifestyle_Score'].iloc[0] == nonsmoker - 1


def test_nonfinite_and_empty_numeric_columns_imputed(tmp_path):
    df = make_synthetic(400)
    df['Fruit_Consumption'] = np.nan
    df.loc[:20, 'Weight_(kg)'] = 0
    csv = tmp_path / 'raw.csv'
    df.to_csv(csv, index=False)
    result = pp.prepare(csv, tmp_path / 'out', target='heart_disease')
    for X in [result.X_train, result.X_val, result.X_test]:
        assert np.isfinite(X.to_numpy(dtype=float)).all()
