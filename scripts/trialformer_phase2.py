# ============================================================
# TrialFormer — Phase 2: Feature Engineering
# Author: Sam Adeyemi
# ============================================================

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r"C:\Users\samoa\Downloads\TrialFormer\output"

print("=" * 60)
print("  TrialFormer Phase 2 — Feature Engineering")
print("=" * 60)

# ── LOAD PHASE 1 OUTPUT ───────────────────────────────────────
print("\n[1/6] Loading Phase 1 dataset...")
df = pd.read_csv(os.path.join(OUTPUT_DIR, "trialformer_phase1.csv"),
                 low_memory=False)
print(f"  Loaded: {len(df):,} trials, {len(df.columns)} columns")

# ── 1. STRUCTURED NUMERIC FEATURES ───────────────────────────
print("\n[2/6] Engineering structured numeric features...")

# Enrollment
df['enrollment'] = pd.to_numeric(df['enrollment'], errors='coerce')
df['log_enrollment'] = np.log1p(df['enrollment'].fillna(0))
df['enrollment_missing'] = df['enrollment'].isna().astype(int)
df['enrollment'] = df['enrollment'].fillna(df['enrollment'].median())

# Number of arms
df['number_of_arms'] = pd.to_numeric(df['number_of_arms'], errors='coerce')
df['number_of_arms'] = df['number_of_arms'].fillna(1)

# Study duration in days
df['start_date']      = pd.to_datetime(df['start_date'], errors='coerce')
df['completion_date'] = pd.to_datetime(df['completion_date'], errors='coerce')
df['study_duration_days'] = (
    df['completion_date'] - df['start_date']
).dt.days
df['study_duration_days'] = df['study_duration_days'].fillna(
    df['study_duration_days'].median()
)
df['log_duration'] = np.log1p(df['study_duration_days'].clip(lower=0))

# Submission year
df['study_first_submitted_date'] = pd.to_datetime(
    df['study_first_submitted_date'], errors='coerce'
)
df['submission_year'] = df['study_first_submitted_date'].dt.year.fillna(2010)

print(f"  Numeric features engineered ✅")

# ── 2. CATEGORICAL ENCODINGS ──────────────────────────────────
print("\n[3/6] Encoding categorical features...")

# Phase
phase_map = {
    'PHASE2': 0, 'PHASE1/PHASE2': 1,
    'PHASE2/PHASE3': 2, 'PHASE3': 3
}
df['phase_encoded'] = df['phase'].map(phase_map).fillna(1)

# Allocation
df['is_randomized'] = (
    df['allocation'].str.upper() == 'RANDOMIZED'
).astype(int)

# Masking
masking_order = {
    'NONE (OPEN LABEL)': 0, 'NONE': 0,
    'SINGLE': 1, 'DOUBLE': 2,
    'TRIPLE': 3, 'QUADRUPLE': 4
}
df['masking_level'] = df['masking'].str.upper().map(
    masking_order
).fillna(0)
df['is_double_blind'] = (df['masking_level'] >= 2).astype(int)

# Sponsor class
df['is_industry'] = (
    df['sponsor_class'].str.upper() == 'INDUSTRY'
).astype(int)

# Enrollment type
df['is_actual_enrollment'] = (
    df['enrollment_type'].str.upper() == 'ACTUAL'
).astype(int)

# Gender
df['gender_encoded'] = df['gender'].map(
    {'ALL': 0, 'FEMALE': 1, 'MALE': 2}
).fillna(0)

# Healthy volunteers
df['healthy_volunteers_encoded'] = (
    df['healthy_volunteers'].str.upper().str.contains('YES', na=False)
).astype(int)

print(f"  Categorical features encoded ✅")

# ── 3. ELIGIBILITY TEXT FEATURES ─────────────────────────────
print("\n[4/6] Engineering eligibility text features...")

df['criteria'] = df['criteria'].fillna('').astype(str)

# Length-based features
df['eligibility_length']       = df['criteria'].str.len()
df['criteria_line_count']      = df['criteria'].str.count('\n')
df['word_count']               = df['criteria'].str.split().str.len()

# Inclusion / exclusion complexity
df['has_inclusion']  = df['criteria'].str.lower().str.contains(
    'inclusion', na=False).astype(int)
df['has_exclusion']  = df['criteria'].str.lower().str.contains(
    'exclusion', na=False).astype(int)
df['both_inc_exc']   = (
    df['has_inclusion'] & df['has_exclusion']
).astype(int)

# Count inclusion/exclusion lines
df['inclusion_count'] = df['criteria'].str.lower().str.count(
    r'(?:inclusion criteria|include|must have|eligible if)'
)
df['exclusion_count'] = df['criteria'].str.lower().str.count(
    r'(?:exclusion criteria|exclude|must not|ineligible)'
)
df['inc_exc_ratio'] = (
    df['inclusion_count'] + 1
) / (df['exclusion_count'] + 1)

# Age restriction features
df['min_age_numeric'] = df['minimum_age'].str.extract(
    r'(\d+)'
).astype(float).fillna(0)
df['max_age_numeric'] = df['maximum_age'].str.extract(
    r'(\d+)'
).astype(float).fillna(999)
df['age_range'] = df['max_age_numeric'] - df['min_age_numeric']
df['is_pediatric']   = (df['max_age_numeric'] <= 18).astype(int)
df['is_elderly_only'] = (df['min_age_numeric'] >= 65).astype(int)

# Trial complexity score
df['trial_complexity_score'] = (
    df['number_of_arms'].fillna(1) *
    np.log1p(df['eligibility_length']) *
    np.log1p(df['study_duration_days'].clip(lower=1))
) / 100

print(f"  Eligibility text features engineered ✅")

# ── 4. CONDITION DOMAIN ENCODING ─────────────────────────────
print("\n[5/6] Encoding therapeutic domain...")

def assign_domain(condition):
    if pd.isna(condition):
        return 'other'
    c = str(condition).lower()
    if any(x in c for x in ['cancer', 'tumor', 'carcinoma',
                              'lymphoma', 'leukemia', 'oncol',
                              'melanoma', 'sarcoma', 'neoplasm']):
        return 'oncology'
    elif any(x in c for x in ['heart', 'cardiac', 'coronary',
                                'hypertension', 'cardiovascular',
                                'myocardial', 'atrial', 'stroke']):
        return 'cardiology'
    elif any(x in c for x in ['diabetes', 'insulin', 'metabolic',
                                'obesity', 'glucose', 'thyroid']):
        return 'metabolic'
    elif any(x in c for x in ['alzheimer', 'parkinson', 'neuro',
                                'multiple sclerosis', 'epilepsy',
                                'depression', 'schizophrenia',
                                'anxiety', 'psychiatric']):
        return 'neuro_psych'
    elif any(x in c for x in ['hiv', 'hepatitis', 'infection',
                                'bacterial', 'viral', 'covid',
                                'influenza', 'pneumonia']):
        return 'infectious'
    elif any(x in c for x in ['arthritis', 'lupus', 'immune',
                                'inflammatory', 'crohn', 'colitis']):
        return 'immunology'
    elif any(x in c for x in ['asthma', 'copd', 'pulmonary',
                                'respiratory', 'lung']):
        return 'respiratory'
    else:
        return 'other'

df['therapeutic_domain'] = df['primary_condition'].apply(assign_domain)
domain_dist = df['therapeutic_domain'].value_counts()
print(f"  Domain distribution:")
for domain, count in domain_dist.items():
    print(f"    {domain:20} {count:,}")

# One-hot encode domain
domain_dummies = pd.get_dummies(
    df['therapeutic_domain'], prefix='domain'
)
df = pd.concat([df, domain_dummies], axis=1)

# ── 5. DOMAIN HOLDOUT SPLIT ───────────────────────────────────
print("\n[6/6] Creating domain holdout split...")

# Oncology + Cardiology = TRAIN domain
# Neuro/Psych = HOLDOUT domain (unseen)
df['domain_split'] = 'train_domain'
df.loc[df['therapeutic_domain'] == 'neuro_psych', 'domain_split'] = 'holdout_domain'

neuro_count = (df['domain_split'] == 'holdout_domain').sum()
print(f"  Neuro/Psych domain holdout: {neuro_count:,} trials")
print(f"  All other domains (train):  {(df['domain_split']=='train_domain').sum():,} trials")

# ── DEFINE FINAL FEATURE SET ──────────────────────────────────
STRUCTURED_FEATURES = [
    'phase_encoded', 'is_randomized', 'masking_level',
    'is_double_blind', 'is_industry', 'is_actual_enrollment',
    'log_enrollment', 'enrollment_missing', 'number_of_arms',
    'log_duration', 'submission_year', 'start_year',
    'gender_encoded', 'healthy_volunteers_encoded',
    'eligibility_length', 'criteria_line_count', 'word_count',
    'has_inclusion', 'has_exclusion', 'both_inc_exc',
    'inclusion_count', 'exclusion_count', 'inc_exc_ratio',
    'min_age_numeric', 'max_age_numeric', 'age_range',
    'is_pediatric', 'is_elderly_only', 'trial_complexity_score'
] + [c for c in df.columns if c.startswith('domain_')]

print(f"\n  Total structured features: {len(STRUCTURED_FEATURES)}")

# ── SAVE ──────────────────────────────────────────────────────
out = os.path.join(OUTPUT_DIR, "trialformer_phase2.csv")
df.to_csv(out, index=False)

# Save feature list
import json
with open(os.path.join(OUTPUT_DIR, "feature_list.json"), 'w') as f:
    json.dump(STRUCTURED_FEATURES, f, indent=2)

print("\n" + "=" * 60)
print("  PHASE 2 COMPLETE ✅")
print("=" * 60)
print(f"\n  Saved: {out}")
print(f"  Total trials:   {len(df):,}")
print(f"  Total features: {len(STRUCTURED_FEATURES)}")
print(f"\n  Label distribution:")
print(f"    SUCCESS: {(df['label']==1).sum():,} ({(df['label']==1).mean()*100:.1f}%)")
print(f"    FAILURE: {(df['label']==0).sum():,} ({(df['label']==0).mean()*100:.1f}%)")
print(f"\n  Splits:")
print(f"    Temporal train: {(df['split']=='train').sum():,}")
print(f"    Temporal test:  {(df['split']=='test').sum():,}")
print(f"    Domain holdout: {(df['domain_split']=='holdout_domain').sum():,}")