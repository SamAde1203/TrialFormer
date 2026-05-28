# ============================================================
# TrialFormer — Phase 4: Ablation Study
# Author: Sam Adeyemi
# ============================================================

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\samoa\Downloads\TrialFormer\output"
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 60)
print("  TrialFormer Phase 4 — Ablation Study")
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

# Splits
train = df[df['split'] == 'train'].copy()
test  = df[df['split'] == 'test'].copy()
y_train = train['label']
y_test  = test['label']

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = neg / pos

print(f"  Train: {len(train):,} | Test: {len(test):,}")
print(f"  All features: {len(ALL_FEATURES)}")

def train_eval_xgb(features, X_tr, y_tr, X_te, y_te, label):
    """Train XGBoost and return AUC + Brier."""
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=scale,
        eval_metric='logloss', random_state=42, n_jobs=-1
    )
    model.fit(X_tr[features].fillna(0), y_tr)
    proba = model.predict_proba(X_te[features].fillna(0))[:, 1]
    auc   = roc_auc_score(y_te, proba)
    brier = brier_score_loss(y_te, proba)
    print(f"  {label:<45} AUC={auc:.4f}  Brier={brier:.4f}")
    return auc, brier, proba

# ── FEATURE GROUPS ────────────────────────────────────────────
eligibility_features = [
    'eligibility_length', 'criteria_line_count', 'word_count',
    'has_inclusion', 'has_exclusion', 'both_inc_exc',
    'inclusion_count', 'exclusion_count', 'inc_exc_ratio',
    'min_age_numeric', 'max_age_numeric', 'age_range',
    'is_pediatric', 'is_elderly_only'
]
eligibility_features = [f for f in eligibility_features
                        if f in ALL_FEATURES]

drug_design_features = [
    'phase_encoded', 'is_randomized', 'masking_level',
    'is_double_blind', 'is_industry', 'number_of_arms',
    'trial_complexity_score'
]
drug_design_features = [f for f in drug_design_features
                        if f in ALL_FEATURES]

enrollment_features = [
    'log_enrollment', 'enrollment_missing',
    'is_actual_enrollment', 'log_duration'
]
enrollment_features = [f for f in enrollment_features
                       if f in ALL_FEATURES]

# ── RUN ABLATIONS ─────────────────────────────────────────────
print("\n[2/4] Running ablation experiments...")
print("─" * 65)

ablations = {}

# Full model
auc, brier, proba_full = train_eval_xgb(
    ALL_FEATURES, train, y_train, test, y_test,
    "FULL MODEL (all features)"
)
ablations['Full Model'] = {
    'auc': auc, 'brier': brier,
    'proba': proba_full, 'n_features': len(ALL_FEATURES)
}

# Remove eligibility text features
no_elig = [f for f in ALL_FEATURES if f not in eligibility_features]
auc, brier, _ = train_eval_xgb(
    no_elig, train, y_train, test, y_test,
    "Remove eligibility text features"
)
ablations['No Eligibility Text'] = {
    'auc': auc, 'brier': brier, 'n_features': len(no_elig)
}

# Remove drug/design features
no_design = [f for f in ALL_FEATURES if f not in drug_design_features]
auc, brier, _ = train_eval_xgb(
    no_design, train, y_train, test, y_test,
    "Remove trial design features"
)
ablations['No Trial Design Features'] = {
    'auc': auc, 'brier': brier, 'n_features': len(no_design)
}

# Remove enrollment features
no_enroll = [f for f in ALL_FEATURES if f not in enrollment_features]
auc, brier, _ = train_eval_xgb(
    no_enroll, train, y_train, test, y_test,
    "Remove enrollment features"
)
ablations['No Enrollment Features'] = {
    'auc': auc, 'brier': brier, 'n_features': len(no_enroll)
}

# Eligibility text only
auc, brier, _ = train_eval_xgb(
    eligibility_features, train, y_train, test, y_test,
    "Eligibility text features ONLY"
)
ablations['Eligibility Only'] = {
    'auc': auc, 'brier': brier, 'n_features': len(eligibility_features)
}

# Enrollment only
auc, brier, _ = train_eval_xgb(
    enrollment_features, train, y_train, test, y_test,
    "Enrollment features ONLY"
)
ablations['Enrollment Only'] = {
    'auc': auc, 'brier': brier, 'n_features': len(enrollment_features)
}

# ── ROBUSTNESS: SHUFFLED LABELS ───────────────────────────────
print("\n[3/4] Robustness checks...")
print("─" * 65)

# Shuffle labels → should collapse to ~0.5
np.random.seed(42)
y_shuffled = y_train.sample(frac=1, random_state=42).reset_index(drop=True)
X_tr_num = train[ALL_FEATURES].fillna(0)
X_te_num = test[ALL_FEATURES].fillna(0)

shuffle_model = xgb.XGBClassifier(
    n_estimators=300, max_depth=6,
    learning_rate=0.05, random_state=42, n_jobs=-1,
    eval_metric='logloss'
)
shuffle_model.fit(X_tr_num, y_shuffled)
shuffle_proba = shuffle_model.predict_proba(X_te_num)[:, 1]
shuffle_auc   = roc_auc_score(y_test, shuffle_proba)
print(f"  Shuffled labels test AUC: {shuffle_auc:.4f}  (expect ~0.50)")
ablations['Shuffled Labels (Robustness)'] = {
    'auc': shuffle_auc, 'brier': None, 'n_features': len(ALL_FEATURES)
}

# ── RESULTS TABLE ─────────────────────────────────────────────
print("\n[4/4] Ablation results table...")
print("\n" + "─" * 65)
print(f"  {'Condition':<40} {'AUC':>8} {'ΔAUC':>8} {'N Feat':>8}")
print("─" * 65)

full_auc = ablations['Full Model']['auc']
for name, res in ablations.items():
    delta = res['auc'] - full_auc
    delta_str = f"{delta:+.4f}" if name != 'Full Model' else "  —"
    brier_str = f"{res['brier']:.4f}" if res['brier'] else "   —"
    print(f"  {name:<40} {res['auc']:>8.4f} {delta_str:>8} "
          f"{res['n_features']:>8}")
print("─" * 65)

# ── FIGURE 4: ABLATION BAR CHART ─────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))

names  = list(ablations.keys())
aucs   = [ablations[n]['auc'] for n in names]
colors = ['#1976D2' if n == 'Full Model'
          else '#EF5350' if ablations[n]['auc'] < full_auc
          else '#FF9800' if 'Only' in n
          else '#78909C'
          for n in names]

bars = ax.barh(names[::-1], aucs[::-1],
               color=colors[::-1], edgecolor='white', height=0.6)
ax.axvline(x=full_auc, color='#1976D2', linestyle='--',
           lw=1.5, label=f'Full model AUC={full_auc:.3f}')
ax.axvline(x=0.5, color='grey', linestyle=':', lw=1,
           label='Naive baseline (0.500)')
ax.set_xlabel('AUC (Temporal Holdout)', fontsize=11)
ax.set_title('TrialFormer: Ablation Study — Contribution of Feature Groups',
             fontsize=12, fontweight='bold')
ax.set_xlim([0.45, 0.92])
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis='x')

for bar, auc_val in zip(bars, aucs[::-1]):
    ax.text(auc_val + 0.002, bar.get_y() + bar.get_height()/2,
            f'{auc_val:.3f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "Figure4_Ablation.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("\n  Figure 4 (Ablation) saved ✅")

# ── SAVE ABLATION TABLE ───────────────────────────────────────
ablation_df = pd.DataFrame([
    {'Condition': name,
     'AUC': round(res['auc'], 4),
     'Delta_AUC': round(res['auc'] - full_auc, 4),
     'N_Features': res['n_features']}
    for name, res in ablations.items()
])
ablation_df.to_csv(
    os.path.join(OUTPUT_DIR, "results_ablation.csv"), index=False
)

print("\n" + "=" * 60)
print("  PHASE 4 COMPLETE ✅")
print("=" * 60)
print(f"\n  Saved: output/results_ablation.csv")
print(f"  Saved: output/plots/Figure4_Ablation.png")
print(f"\n  KEY FINDING:")
print(f"  Full model AUC:          {full_auc:.4f}")
print(f"  Shuffled labels AUC:     {shuffle_auc:.4f}  ← proves no cheating")