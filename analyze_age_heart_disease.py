#!/usr/bin/env python3
"""Describe Heart_Disease prevalence by Age_Category in the compatible CVD dataset.

NOTE: this is the `CVD_cleaned.csv` from Cardiovascular.zip, NOT the original
`dataset_under_40.csv` (absent from this repo). No model is trained here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

UNDER40 = ['18-24', '25-29', '30-34', '35-39']
ORDER = UNDER40 + ['40-44', '45-49', '50-54', '55-59', '60-64', '65-69', '70-74', '75-79', '80+']


def describe(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby('Age_Category', observed=True)['HD'].agg(['size', 'sum'])
    g.columns = ['n', 'hd_yes']
    g['hd_no'] = g['n'] - g['hd_yes']
    g['prevalence_pct'] = (100.0 * g['hd_yes'] / g['n']).round(3)
    return g.reindex([a for a in ORDER if a in g.index])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', help='raw CVD CSV, e.g. CVD_cleaned.csv')
    ap.add_argument('--out', default='results/age_heart_disease_breakdown.csv')
    args = ap.parse_args()

    data = pd.read_csv(args.csv)
    data['HD'] = (data['Heart_Disease'].astype(str).str.strip().str.lower() == 'yes').astype(int)
    data['Age_Category'] = data['Age_Category'].astype(str).str.strip()

    per_age = describe(data)
    under = data[data['Age_Category'].isin(UNDER40)]
    above = data[~data['Age_Category'].isin(UNDER40)]
    known = data[data['Age_Category'].isin(ORDER)]
    unknown = data[~data['Age_Category'].isin(ORDER)]

    print(f'rows={len(data)}  HD=yes={int(data.HD.sum())}  HD=no={int((1-data.HD).sum())}')
    print(f'known age categories={len(known)}  unknown={len(unknown)}\n')

    print('=== FULL AGE BREAKDOWN (n, HD yes, HD no, prevalence %) ===')
    print(per_age.to_string())

    for label, subset in [('UNDER 40 (18-24..35-39)', under), ('40 and ABOVE (40-44..80+)', above)]:
        n = len(subset); yes = int(subset.HD.sum())
        print(f'\n{label}: n={n}  HD_yes={yes}  HD_no={n-yes}  prevalence={100.0*yes/n:.3f}%')

    print('\n=== UNDER-40 vs ABOVE-40, by sex ===')
    data['age_group'] = data['Age_Category'].map(lambda a: 'under40' if a in UNDER40 else '40plus')
    sex = data.groupby(['age_group', 'Sex'], observed=True)['HD'].agg(['size', 'sum'])
    sex.columns = ['n', 'hd_yes']; sex['prevalence_pct'] = (100 * sex.hd_yes / sex.n).round(3)
    print(sex.to_string())

    per_age.to_csv(args.out, encoding='utf-8')
    print(f'\nsaved age table -> {args.out}')


if __name__ == '__main__':
    main()
