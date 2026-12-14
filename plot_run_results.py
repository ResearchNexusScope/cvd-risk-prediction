"""Generate plots for a train_all.py run, in the same style as the app's v1 plots.

Reads a run directory (metrics.csv + predictions/*.csv) and writes:
  combined_model_comparison.png, minority_class_comparison.png,
  radar_plot_comparison.png, roc_curves.png, pr_curves.png,
  calibration_curves.png, confusion_matrices.png
"""
from __future__ import annotations

import argparse
from math import pi
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_curve)

COLORS = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']


def load(run: Path):
    metrics = pd.read_csv(run / 'metrics.csv')
    preds = {}
    for path in sorted((run / 'predictions').glob('*.csv')):
        preds[path.stem] = pd.read_csv(path)
    return metrics, preds


def model_name(slug: str) -> str:
    return slug.replace('_', ' ').title()


def bar_metrics(metrics: pd.DataFrame, out: Path):
    labels = metrics['model'].tolist()
    fields = [('precision', 'Precision', 'lightcoral'), ('recall', 'Recall', 'mediumseagreen'),
              ('f1', 'F1', 'goldenrod'), ('average_precision', 'PR-AUC', 'mediumpurple'),
              ('roc_auc', 'ROC-AUC', 'steelblue')]
    x = np.arange(len(labels))
    width = 0.15
    fig, ax = plt.subplots(figsize=(14, 7))
    rects = []
    for i, (col, name, color) in enumerate(fields):
        rects.append(ax.bar(x + (i - 2) * width, metrics[col], width, label=name, color=color))
    ax.set_ylabel('Scores')
    ax.set_title('Comparison of Models on Various Metrics (positive class = Heart Disease)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.legend(loc='lower left', bbox_to_anchor=(1, 0.5))
    ax.set_ylim(0, 1.1)
    for group in rects:
        for rect in group:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.2f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    plt.savefig(out / 'combined_model_comparison.png', dpi=300)
    plt.close()


def bar_minority(metrics: pd.DataFrame, out: Path):
    labels = metrics['model'].tolist()
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    groups = [
        ax.bar(x - width, metrics['precision'], width, label='Precision (Heart Disease)', color='salmon'),
        ax.bar(x, metrics['recall'], width, label='Recall (Heart Disease)', color='crimson'),
        ax.bar(x + width, metrics['f1'], width, label='F1-Score (Heart Disease)', color='darkred'),
    ]
    ax.set_ylabel('Score')
    ax.set_title('Model Performance on Minority Class (Heart Disease = Yes)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    for group in groups:
        for rect in group:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.2f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(out / 'minority_class_comparison.png', dpi=300)
    plt.close()


def radar(metrics: pd.DataFrame, out: Path):
    categories = ['Precision', 'Recall', 'F1', 'PR-AUC', 'ROC-AUC']
    cols = ['precision', 'recall', 'f1', 'average_precision', 'roc_auc']
    n = len(categories)
    angles = [i / float(n) * 2 * pi for i in range(n)]
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    for i, (_, row) in enumerate(metrics.iterrows()):
        values = [row[c] for c in cols]
        values += values[:1]
        color = COLORS[i % len(COLORS)]
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=row['model'], color=color)
        ax.fill(angles, values, alpha=0.06, color=color)
    plt.xticks(angles[:-1], categories, color='black', size=12)
    ax.set_rlabel_position(30)
    plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ['0.2', '0.4', '0.6', '0.8', '1.0'], color='grey', size=10)
    plt.ylim(0, 1.05)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title('Model Performance Radar Chart', size=15, y=1.1)
    plt.tight_layout()
    plt.savefig(out / 'radar_plot_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


def roc(preds: dict, out: Path):
    plt.figure(figsize=(10, 8))
    for i, (slug, df) in enumerate(preds.items()):
        fpr, tpr, _ = roc_curve(df['actual'], df['probability'])
        auc = np.trapezoid(tpr, fpr)
        plt.plot(fpr, tpr, color=COLORS[i % len(COLORS)], lw=2,
                 label=f'{model_name(slug)} (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (Target: Heart Disease)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out / 'roc_curves.png', dpi=300)
    plt.close()


def pr(preds: dict, out: Path):
    plt.figure(figsize=(10, 8))
    for i, (slug, df) in enumerate(preds.items()):
        precision, recall, _ = precision_recall_curve(df['actual'], df['probability'])
        ap = average_precision_score(df['actual'], df['probability'])
        plt.plot(recall, precision, color=COLORS[i % len(COLORS)], lw=2,
                 label=f'{model_name(slug)} (AP = {ap:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (Target: Heart Disease)')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(out / 'pr_curves.png', dpi=300)
    plt.close()


def calibration(preds: dict, out: Path):
    plt.figure(figsize=(10, 8))
    ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
    ax2 = plt.subplot2grid((3, 1), (2, 0))
    ax1.plot([0, 1], [0, 1], 'k:', label='Perfectly calibrated')
    for i, (slug, df) in enumerate(preds.items()):
        prob = df['probability'].to_numpy()
        frac_pos, mean_pred = calibration_curve(df['actual'], prob, n_bins=10)
        color = COLORS[i % len(COLORS)]
        ax1.plot(mean_pred, frac_pos, 's-', color=color, label=model_name(slug))
        ax2.hist(prob, range=(0, 1), bins=10, label=model_name(slug), histtype='step', lw=2, color=color)
    ax1.set_ylabel('Fraction of positives')
    ax1.set_ylim([-0.05, 1.05])
    ax1.legend(loc='lower right', fontsize=8)
    ax1.set_title('Calibration Plots (Reliability Curve)')
    ax2.set_xlabel('Mean predicted value')
    ax2.set_ylabel('Count')
    ax2.legend(loc='upper center', ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out / 'calibration_curves.png', dpi=300)
    plt.close()


def confusion(preds: dict, out: Path):
    n = len(preds)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).flatten()
    for i, (slug, df) in enumerate(preds.items()):
        ax = axes[i]
        cm = confusion_matrix(df['actual'], df['prediction'], labels=[0, 1])
        im = ax.imshow(cm, cmap='Blues')
        ax.set_title(model_name(slug), fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['No', 'Yes'])
        ax.set_yticklabels(['No', 'Yes'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha='center', va='center',
                        color='white' if cm[r, c] > cm.max() / 2 else 'black', fontsize=10)
    for j in range(n, len(axes)):
        axes[j].axis('off')
    fig.suptitle('Confusion Matrices (Test Set)', fontsize=14)
    plt.tight_layout()
    plt.savefig(out / 'confusion_matrices.png', dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', help='run directory, e.g. results/retrain_combined_brfss_nhanes_20261206_163500')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    run = Path(args.run)
    out = Path(args.output) if args.output else Path('plots') / run.name
    out.mkdir(parents=True, exist_ok=True)
    metrics, preds = load(run)
    if len(preds) == 0:
        raise SystemExit(f'no predictions/*.csv found in {run}')
    bar_metrics(metrics, out)
    bar_minority(metrics, out)
    radar(metrics, out)
    roc(preds, out)
    pr(preds, out)
    calibration(preds, out)
    confusion(preds, out)
    print('plots written to', out)


if __name__ == '__main__':
    main()
