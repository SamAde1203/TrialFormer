# ============================================================
# TrialFormer — Phase 3: XGBoost Baseline Model
# Author: Sam Adeyemi
# ============================================================

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    roc_auc_score, brier_score_loss, accuracy_score,
    classification_report, confusion_matrix, roc_curve
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUTPUT_DIR = r"C:\Users\samoa\Downloads\TrialFormer\output"
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("  TrialFormer Phase 3 — XGBoost Baseline Models")
print("=" * 60)

# ── LOAD DATA ─────────────────────────────────────────────────
print("\n[1/5] Loading Phase 2 dataset...")
df = pd.read_csv(os.path.join(OUTPUT_DIR, "trialformer_phase2.csv"),
                 low_memory=False)

with open(os.path.join(OUTPUT_DIR, "feature_list.json")) as f:
    FEATURES = json.load(f)

# Keep only numeric features that exist in df — exclude string columns
FEATURES = [f for f in FEATURES if f in df.columns]
FEATURES = [f for f in FEATURES
            if df[f].dtype in ['int64', 'float64', 'int32', 'float32']]
print(f"  Numeric features confirmed: {len(FEATURES)}")
print(f"  Feature list: {FEATURES}")
print(f"  Loaded: {len(df):,} trials | Features: {len(FEATURES)}")

# ── DEFINE SPLITS ─────────────────────────────────────────────
print("\n[2/5] Preparing train/test splits...")

# TEMPORAL SPLIT
train_temp = df[df['split'] == 'train'].copy()
test_temp  = df[df['split'] == 'test'].copy()

X_train = train_temp[FEATURES].fillna(0)
y_train = train_temp['label']
X_test  = test_temp[FEATURES].fillna(0)
y_test  = test_temp['label']

# DOMAIN HOLDOUT SPLIT (train on non-neuro, test on neuro)
train_dom = df[
    (df['domain_split'] == 'train_domain') &
    (df['split'] == 'train')
].copy()
test_dom = df[df['domain_split'] == 'holdout_domain'].copy()

X_train_dom = train_dom[FEATURES].fillna(0)
y_train_dom = train_dom['label']
X_test_dom  = test_dom[FEATURES].fillna(0)
y_test_dom  = test_dom['label']

print(f"  Temporal — Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"  Domain   — Train: {len(X_train_dom):,} | Test: {len(X_test_dom):,}")

# ── TRAIN MODELS ──────────────────────────────────────────────
print("\n[3/5] Training baseline models...")

# Scale pos weight for class imbalance
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = neg / pos
print(f"  Class imbalance ratio: {scale:.2f} (used as scale_pos_weight)")

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, class_weight='balanced', random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, class_weight='balanced',
        random_state=42, n_jobs=-1
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=500, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=scale,
        use_label_encoder=False, eval_metric='logloss',
        random_state=42, n_jobs=-1
    )
}

results = {}

for name, model in models.items():
    print(f"\n  Training {name}...")
    model.fit(X_train, y_train)
    
    # Temporal test
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred       = model.predict(X_test)
    
    auc    = roc_auc_score(y_test, y_pred_proba)
    brier  = brier_score_loss(y_test, y_pred_proba)
    acc    = accuracy_score(y_test, y_pred)
    
    # Domain holdout test
    y_pred_dom_proba = model.predict_proba(X_test_dom)[:, 1]
    auc_dom = roc_auc_score(y_test_dom, y_pred_dom_proba)
    brier_dom = brier_score_loss(y_test_dom, y_pred_dom_proba)
    
    results[name] = {
        'model': model,
        'y_pred_proba': y_pred_proba,
        'auc_temporal': auc,
        'brier_temporal': brier,
        'accuracy_temporal': acc,
        'y_pred_dom_proba': y_pred_dom_proba,
        'auc_domain': auc_dom,
        'brier_domain': brier_dom
    }
    
    print(f"    Temporal AUC:  {auc:.4f}")
    print(f"    Temporal Brier:{brier:.4f}")
    print(f"    Accuracy:      {acc:.4f}")
    print(f"    Domain AUC:    {auc_dom:.4f}")

# Naive baseline (always predict majority class)
naive_auc = 0.5
naive_brier = brier_score_loss(
    y_test, np.full(len(y_test), y_train.mean())
)
print(f"\n  Naive baseline AUC:   {naive_auc:.4f}")
print(f"  Naive baseline Brier: {naive_brier:.4f}")

# ── RESULTS TABLE ─────────────────────────────────────────────
print("\n[4/5] Results summary...")
print("\n" + "─" * 75)
print(f"  {'Model':<25} {'AUC':>8} {'Brier':>8} {'Acc':>8} {'AUC-Dom':>10}")
print("─" * 75)
print(f"  {'Naive Baseline':<25} {'0.500':>8} {naive_brier:>8.4f} {'--':>8} {'--':>10}")
for name, r in results.items():
    print(f"  {name:<25} {r['auc_temporal']:>8.4f} "
          f"{r['brier_temporal']:>8.4f} "
          f"{r['accuracy_temporal']:>8.4f} "
          f"{r['auc_domain']:>10.4f}")
print("─" * 75)

# ── XGBoost FEATURE IMPORTANCE ────────────────────────────────
xgb_model = results['XGBoost']['model']
importance = pd.DataFrame({
    'feature': FEATURES,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False).head(15)

print(f"\n  Top 15 XGBoost Features:")
for _, row in importance.iterrows():
    bar = '█' * int(row['importance'] * 200)
    print(f"    {row['feature']:35} {row['importance']:.4f} {bar}")

# ── GENERATE FIGURES ──────────────────────────────────────────
print("\n[5/5] Generating publication figures...")

# ── FIGURE 1: ROC CURVES ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('TrialFormer: ROC Curves — Temporal & Domain Holdout',
             fontsize=14, fontweight='bold')

colors = ['#2196F3', '#FF9800', '#4CAF50']
for ax, split_key, split_label, y_true in [
    (axes[0], 'y_pred_proba', 'Temporal Holdout', y_test),
    (axes[1], 'y_pred_dom_proba', 'Domain Holdout (Neuro/Psych)', y_test_dom)
]:
    for (name, r), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, r[split_key])
        auc_key = 'auc_temporal' if split_key == 'y_pred_proba' else 'auc_domain'
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC={r[auc_key]:.3f})")
    ax.plot([0,1],[0,1],'k--', lw=1, label='Naive (AUC=0.500)')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(split_label, fontsize=12)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0,1]); ax.set_ylim([0,1])

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "Figure1_ROC_Curves.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 1 (ROC Curves) saved ✅")

# ── FIGURE 2: CALIBRATION PLOT ────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0,1],[0,1],'k--', label='Perfect calibration', lw=1.5)
for (name, r), color in zip(results.items(), colors):
    fraction_pos, mean_pred = calibration_curve(
        y_test, r['y_pred_proba'], n_bins=10
    )
    ax.plot(mean_pred, fraction_pos, 's-', color=color,
            label=name, lw=2, markersize=6)
ax.set_xlabel('Mean Predicted Probability', fontsize=11)
ax.set_ylabel('Fraction of Positives', fontsize=11)
ax.set_title('TrialFormer: Calibration Curves (Temporal Holdout)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "Figure2_Calibration.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 2 (Calibration) saved ✅")

# ── FIGURE 3: FEATURE IMPORTANCE ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
colors_imp = ['#1976D2' if 'domain' not in f else '#FF7043'
              for f in importance['feature']]
bars = ax.barh(importance['feature'][::-1],
               importance['importance'][::-1],
               color=colors_imp[::-1], edgecolor='white', height=0.7)
ax.set_xlabel('Feature Importance (XGBoost)', fontsize=11)
ax.set_title('TrialFormer: Top 15 Structural Success Signal Features',
             fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "Figure3_FeatureImportance.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 3 (Feature Importance) saved ✅")

# ── SAVE RESULTS TABLE ────────────────────────────────────────
results_table = pd.DataFrame([
    {
        'Model': 'Naive Baseline',
        'AUC_Temporal': 0.500,
        'Brier_Temporal': round(naive_brier, 4),
        'Accuracy_Temporal': round(y_train.mean(), 4),
        'AUC_Domain': 0.500,
        'Brier_Domain': round(naive_brier, 4)
    }
] + [
    {
        'Model': name,
        'AUC_Temporal': round(r['auc_temporal'], 4),
        'Brier_Temporal': round(r['brier_temporal'], 4),
        'Accuracy_Temporal': round(r['accuracy_temporal'], 4),
        'AUC_Domain': round(r['auc_domain'], 4),
        'Brier_Domain': round(r['brier_domain'], 4)
    }
    for name, r in results.items()
])

results_table.to_csv(
    os.path.join(OUTPUT_DIR, "results_baseline.csv"), index=False
)

print("\n" + "=" * 60)
print("  PHASE 3 COMPLETE ✅")
print("=" * 60)
print(f"\n  Results saved: output/results_baseline.csv")
print(f"  Plots saved:   output/plots/")
print(f"\n  FINAL RESULTS:")
print(results_table.to_string(index=False))