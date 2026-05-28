# ============================================================
# TrialFormer — Phase 5: Generalisation Stress Tests
# Training size sensitivity + Sponsor holdout
# Author: Sam Adeyemi
# ============================================================

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import roc_auc_score, brier_score_loss
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\samoa\Downloads\TrialFormer\output"
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("  TrialFormer Phase 5 — Generalisation Stress Tests")
print("=" * 60)

# ── LOAD DATA ─────────────────────────────────────────────────
print("\n[1/4] Loading dataset...")
df = pd.read_csv(os.path.join(OUTPUT_DIR, "trialformer_phase2.csv"),
                 low_memory=False)

with open(os.path.join(OUTPUT_DIR, "feature_list.json")) as f:
    ALL_FEATURES = json.load(f)
ALL_FEATURES = [f for f in ALL_FEATURES if f in df.columns]
ALL_FEATURES = [f for f in ALL_FEATURES
                if df[f].dtype in ['int64','float64','int32','float32']]

train = df[df['split'] == 'train'].copy()
test  = df[df['split'] == 'test'].copy()
y_train = train['label']
y_test  = test['label']
X_train = train[ALL_FEATURES].fillna(0)
X_test  = test[ALL_FEATURES].fillna(0)

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = neg / pos

print(f"  Train: {len(train):,} | Test: {len(test):,}")
print(f"  Features: {len(ALL_FEATURES)}")

def make_xgb(scale_pos):
    return xgb.XGBClassifier(
        n_estimators=300, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=scale_pos,
        eval_metric='logloss', random_state=42, n_jobs=-1
    )

# ── TEST 1: TRAINING SIZE SENSITIVITY ─────────────────────────
print("\n[2/4] Training size sensitivity...")
print("─" * 55)

fractions  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
size_results = []

for frac in fractions:
    n = int(len(train) * frac)
    sample = train.sample(n=n, random_state=42)
    X_s = sample[ALL_FEATURES].fillna(0)
    y_s = sample['label']

    sc = (y_s == 0).sum() / max((y_s == 1).sum(), 1)
    model = make_xgb(sc)
    model.fit(X_s, y_s)
    proba = model.predict_proba(X_test)[:, 1]
    auc   = roc_auc_score(y_test, proba)
    brier = brier_score_loss(y_test, proba)

    size_results.append({
        'fraction': frac,
        'n_train': n,
        'auc': auc,
        'brier': brier
    })
    print(f"  {int(frac*100):3}% ({n:,} trials) → AUC={auc:.4f}  Brier={brier:.4f}")

size_df = pd.DataFrame(size_results)

# ── TEST 2: SPONSOR HOLDOUT ───────────────────────────────────
print("\n[3/4] Sponsor holdout tests...")
print("─" * 55)

sponsor_results = []

# Check what sponsor classes exist
if 'sponsor_class' in df.columns:
    print(f"  Sponsor classes: {df['sponsor_class'].value_counts().to_dict()}")

    sponsor_classes = df['sponsor_class'].dropna().unique()

    for holdout_class in ['INDUSTRY', 'NIH', 'OTHER_GOV', 'INDIVIDUAL',
                           'NETWORK', 'UNKNOWN', 'FED']:
        holdout_mask = (
            df['sponsor_class'].str.upper() == holdout_class.upper()
        )
        if holdout_mask.sum() < 100:
            continue

        # Train: all train-split trials NOT in holdout class
        train_sp = df[
            (df['split'] == 'train') &
            (df['sponsor_class'].str.upper() != holdout_class.upper())
        ]
        # Test: holdout class only (any split)
        test_sp = df[
            df['sponsor_class'].str.upper() == holdout_class.upper()
        ]

        if len(train_sp) < 500 or len(test_sp) < 50:
            continue

        X_tr = train_sp[ALL_FEATURES].fillna(0)
        y_tr = train_sp['label']
        X_te = test_sp[ALL_FEATURES].fillna(0)
        y_te = test_sp['label']

        if y_te.nunique() < 2:
            print(f"  {holdout_class}: skipped (single class in test)")
            continue

        sc = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        model = make_xgb(sc)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        auc   = roc_auc_score(y_te, proba)
        brier = brier_score_loss(y_te, proba)

        sponsor_results.append({
            'holdout_sponsor': holdout_class,
            'n_train': len(train_sp),
            'n_test': len(test_sp),
            'auc': auc,
            'brier': brier
        })
        print(f"  Holdout={holdout_class:<15} "
              f"Train={len(train_sp):,} Test={len(test_sp):,} "
              f"AUC={auc:.4f}")

sponsor_df = pd.DataFrame(sponsor_results) if sponsor_results else pd.DataFrame()

# ── TEST 3: PHASE HOLDOUT ─────────────────────────────────────
print("\n  Phase holdout tests...")
phase_results = []

for holdout_phase in ['PHASE2', 'PHASE3', 'PHASE2/PHASE3']:
    train_ph = df[
        (df['split'] == 'train') &
        (df['phase'] != holdout_phase)
    ]
    test_ph = df[df['phase'] == holdout_phase]

    if len(train_ph) < 500 or len(test_ph) < 50:
        continue
    if test_ph['label'].nunique() < 2:
        continue

    X_tr = train_ph[ALL_FEATURES].fillna(0)
    y_tr = train_ph['label']
    X_te = test_ph[ALL_FEATURES].fillna(0)
    y_te = test_ph['label']

    sc = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = make_xgb(sc)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    auc   = roc_auc_score(y_te, proba)

    phase_results.append({
        'holdout_phase': holdout_phase,
        'n_train': len(train_ph),
        'n_test': len(test_ph),
        'auc': auc
    })
    print(f"  Holdout={holdout_phase:<20} "
          f"Train={len(train_ph):,} Test={len(test_ph):,} "
          f"AUC={auc:.4f}")

phase_df = pd.DataFrame(phase_results) if phase_results else pd.DataFrame()

# ── GENERATE FIGURES ──────────────────────────────────────────
print("\n[4/4] Generating generalisation figures...")

# ── FIGURE 5: TRAINING SIZE SENSITIVITY ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('TrialFormer: Generalisation Stress Tests',
             fontsize=13, fontweight='bold')

# AUC curve
ax = axes[0]
ax.plot(size_df['n_train'], size_df['auc'],
        'o-', color='#1976D2', lw=2.5, markersize=7, label='XGBoost AUC')
ax.axhline(y=0.5, color='grey', linestyle=':', lw=1.5,
           label='Naive baseline (0.500)')
ax.axhline(y=size_df['auc'].iloc[-1], color='#4CAF50',
           linestyle='--', lw=1.5, alpha=0.7,
           label=f'Full model ({size_df["auc"].iloc[-1]:.3f})')
ax.fill_between(size_df['n_train'],
                size_df['auc'] - 0.01,
                size_df['auc'] + 0.01,
                alpha=0.1, color='#1976D2')
ax.set_xlabel('Training Set Size (trials)', fontsize=11)
ax.set_ylabel('AUC (Temporal Holdout)', fontsize=11)
ax.set_title('Learning Curve: AUC vs Training Size', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim([0.45, 0.95])

# Brier score curve
ax2 = axes[1]
ax2.plot(size_df['n_train'], size_df['brier'],
         's-', color='#FF7043', lw=2.5, markersize=7, label='Brier Score')
ax2.axhline(y=0.2379, color='grey', linestyle=':',
            lw=1.5, label='Naive Brier (0.238)')
ax2.set_xlabel('Training Set Size (trials)', fontsize=11)
ax2.set_ylabel('Brier Score (lower = better)', fontsize=11)
ax2.set_title('Learning Curve: Calibration vs Training Size', fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "Figure5_LearningCurve.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 5 (Learning Curves) saved ✅")

# ── FIGURE 6: SPONSOR + PHASE HOLDOUT ────────────────────────
n_plots = (1 if sponsor_df.empty else 1) + (1 if phase_df.empty else 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('TrialFormer: Holdout Generalisation Tests',
             fontsize=13, fontweight='bold')

# Sponsor holdout
ax = axes[0]
if not sponsor_df.empty:
    colors_sp = ['#4CAF50' if a >= 0.75 else '#FF9800' if a >= 0.65
                 else '#EF5350' for a in sponsor_df['auc']]
    bars = ax.bar(sponsor_df['holdout_sponsor'],
                  sponsor_df['auc'],
                  color=colors_sp, edgecolor='white', width=0.6)
    ax.axhline(y=0.5, color='grey', linestyle=':', lw=1.5,
               label='Naive baseline')
    ax.axhline(y=0.8759, color='#1976D2', linestyle='--',
               lw=1.5, label='Temporal AUC (0.876)')
    for bar, auc_v in zip(bars, sponsor_df['auc']):
        ax.text(bar.get_x() + bar.get_width()/2,
                auc_v + 0.005, f'{auc_v:.3f}',
                ha='center', fontsize=9, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=11)
    ax.set_title('Sponsor Class Holdout Generalisation', fontsize=11)
    ax.set_ylim([0.45, 0.95])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
else:
    ax.text(0.5, 0.5, 'Sponsor holdout\nnot applicable',
            ha='center', va='center', transform=ax.transAxes)

# Phase holdout
ax = axes[1]
if not phase_df.empty:
    colors_ph = ['#4CAF50' if a >= 0.75 else '#FF9800' if a >= 0.65
                 else '#EF5350' for a in phase_df['auc']]
    bars = ax.bar(phase_df['holdout_phase'],
                  phase_df['auc'],
                  color=colors_ph, edgecolor='white', width=0.5)
    ax.axhline(y=0.5, color='grey', linestyle=':', lw=1.5,
               label='Naive baseline')
    ax.axhline(y=0.8759, color='#1976D2', linestyle='--',
               lw=1.5, label='Temporal AUC (0.876)')
    for bar, auc_v in zip(bars, phase_df['auc']):
        ax.text(bar.get_x() + bar.get_width()/2,
                auc_v + 0.005, f'{auc_v:.3f}',
                ha='center', fontsize=9, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=11)
    ax.set_title('Trial Phase Holdout Generalisation', fontsize=11)
    ax.set_ylim([0.45, 0.95])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
else:
    ax.text(0.5, 0.5, 'Phase holdout\nnot applicable',
            ha='center', va='center', transform=ax.transAxes)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "Figure6_HoldoutTests.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 6 (Holdout Tests) saved ✅")

# ── SAVE ALL RESULTS ──────────────────────────────────────────
size_df.to_csv(os.path.join(OUTPUT_DIR,
               "results_size_sensitivity.csv"), index=False)
if not sponsor_df.empty:
    sponsor_df.to_csv(os.path.join(OUTPUT_DIR,
                      "results_sponsor_holdout.csv"), index=False)
if not phase_df.empty:
    phase_df.to_csv(os.path.join(OUTPUT_DIR,
                    "results_phase_holdout.csv"), index=False)

print("\n" + "=" * 60)
print("  PHASE 5 COMPLETE ✅")
print("=" * 60)
print(f"\n  Learning Curve Summary:")
print(f"    10% training ({size_df['n_train'].iloc[0]:,}):  "
      f"AUC={size_df['auc'].iloc[0]:.4f}")
print(f"    50% training ({size_df['n_train'].iloc[4]:,}): "
      f"AUC={size_df['auc'].iloc[4]:.4f}")
print(f"   100% training ({size_df['n_train'].iloc[-1]:,}): "
      f"AUC={size_df['auc'].iloc[-1]:.4f}")

if not sponsor_df.empty:
    print(f"\n  Sponsor Holdout:")
    for _, row in sponsor_df.iterrows():
        print(f"    {row['holdout_sponsor']:<15} AUC={row['auc']:.4f}")

if not phase_df.empty:
    print(f"\n  Phase Holdout:")
    for _, row in phase_df.iterrows():
        print(f"    {row['holdout_phase']:<20} AUC={row['auc']:.4f}")

print(f"\n  All figures saved to: output/plots/")
print(f"  All results saved to: output/")