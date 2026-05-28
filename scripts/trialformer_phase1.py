# ============================================================
# TrialFormer — Phase 1: Data Extraction & Label Engineering
# FINAL CORRECTED — 2026 AACT Uppercase Schema
# Author: Sam Adeyemi
# ============================================================

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

DATA_DIR  = r"C:\Users\samoa\Downloads\TrialFormer\data\aact_files"
OUTPUT_DIR = r"C:\Users\samoa\Downloads\TrialFormer\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  TrialFormer Phase 1 — FINAL CORRECTED (2026 AACT Schema)")
print("=" * 60)

# ── 1. LOAD STUDIES ───────────────────────────────────────────
print("\n[1/7] Loading studies.txt...")
studies = pd.read_csv(
    os.path.join(DATA_DIR, "studies.txt"),
    sep="|", low_memory=False,
    usecols=["nct_id", "overall_status", "phase", "study_type",
             "enrollment", "enrollment_type", "start_date",
             "completion_date", "primary_completion_date",
             "study_first_submitted_date",
             "number_of_arms", "number_of_groups",
             "why_stopped", "source"]
)
print(f"  Studies loaded: {len(studies):,}")

# ── 2. LOAD DESIGNS ───────────────────────────────────────────
print("\n[2/7] Loading designs.txt...")
designs_raw = pd.read_csv(os.path.join(DATA_DIR, "designs.txt"),
                           sep="|", low_memory=False)
design_keep = [c for c in ["nct_id", "allocation", "intervention_model",
               "primary_purpose", "masking"] if c in designs_raw.columns]
designs = designs_raw[design_keep].drop_duplicates(subset='nct_id')
print(f"  Designs loaded: {len(designs):,} | Cols: {design_keep}")

# ── 3. LOAD SPONSORS ──────────────────────────────────────────
print("\n[3/7] Loading sponsors.txt...")
sponsors_raw = pd.read_csv(os.path.join(DATA_DIR, "sponsors.txt"),
                            sep="|", low_memory=False)
sponsors = sponsors_raw[
    sponsors_raw['lead_or_collaborator'] == 'LEAD'
][['nct_id', 'agency_class', 'name']].drop_duplicates(subset='nct_id')

# Handle case sensitivity for lead_or_collaborator
if len(sponsors) == 0:
    sponsors = sponsors_raw[
        sponsors_raw['lead_or_collaborator'].str.upper() == 'LEAD'
    ][['nct_id', 'agency_class', 'name']].drop_duplicates(subset='nct_id')
print(f"  Sponsors loaded: {len(sponsors):,}")

# ── 4. LOAD INTERVENTIONS ─────────────────────────────────────
print("\n[4/7] Loading interventions.txt...")
interventions = pd.read_csv(
    os.path.join(DATA_DIR, "interventions.txt"),
    sep="|", low_memory=False
)
int_keep = [c for c in ["nct_id", "intervention_type", "name"]
            if c in interventions.columns]
interventions = interventions[int_keep]
print(f"  Interventions loaded: {len(interventions):,}")
print(f"  Intervention types: {interventions['intervention_type'].unique()[:8]}")

# ── 5. LOAD ELIGIBILITIES ─────────────────────────────────────
print("\n[5/7] Loading eligibilities.txt...")
eligibilities = pd.read_csv(
    os.path.join(DATA_DIR, "eligibilities.txt"),
    sep="|", low_memory=False
)
elig_keep = [c for c in ["nct_id", "criteria", "gender",
             "minimum_age", "maximum_age", "healthy_volunteers"]
             if c in eligibilities.columns]
eligibilities = eligibilities[elig_keep]
print(f"  Eligibilities loaded: {len(eligibilities):,}")

# ── 6. LOAD CONDITIONS ────────────────────────────────────────
print("\n[6/7] Loading conditions.txt...")
conditions = pd.read_csv(
    os.path.join(DATA_DIR, "conditions.txt"),
    sep="|", low_memory=False
)
cond_keep = [c for c in ["nct_id", "name", "downcase_name"]
             if c in conditions.columns]
conditions = conditions[cond_keep]
print(f"  Conditions loaded: {len(conditions):,}")

# ── 7. FILTER + LABEL ─────────────────────────────────────────
print("\n[7/7] Applying filters and engineering labels...")

df = studies.copy()

# Phase filter — UPPERCASE 2026 values
target_phases = ['PHASE2', 'PHASE3', 'PHASE2/PHASE3', 'PHASE1/PHASE2']
df = df[df['phase'].isin(target_phases)]
print(f"  After phase filter:         {len(df):,}")

# Interventional only
df = df[df['study_type'] == 'INTERVENTIONAL']
print(f"  After study_type filter:    {len(df):,}")

# Drug/Biologic filter
drug_ncts = interventions[
    interventions['intervention_type'].str.upper().isin(['DRUG', 'BIOLOGICAL'])
]['nct_id'].unique()
df = df[df['nct_id'].isin(drug_ncts)]
print(f"  After drug/biologic filter: {len(df):,}")

# Known outcome — UPPERCASE
target_status = ['COMPLETED', 'TERMINATED', 'WITHDRAWN', 'SUSPENDED']
df = df[df['overall_status'].isin(target_status)]
print(f"  After status filter:        {len(df):,}")

# ── LABEL ENGINEERING ─────────────────────────────────────────
df['label'] = np.where(df['overall_status'] == 'COMPLETED', 1, 0)
label_counts = df['label'].value_counts()
print(f"\n  SUCCESS (label=1): {label_counts.get(1, 0):,}")
print(f"  FAILURE (label=0): {label_counts.get(0, 0):,}")
print(f"  Class balance:     {label_counts.get(1,0)/len(df)*100:.1f}% success")

# ── TEMPORAL SPLIT ────────────────────────────────────────────
df['start_date'] = pd.to_datetime(df['start_date'], errors='coerce')
df['start_year']  = df['start_date'].dt.year
df['split'] = np.where(df['start_year'] <= 2018, 'train', 'test')
print(f"\n  Train set (≤2018): {(df['split']=='train').sum():,}")
print(f"  Test set  (>2018): {(df['split']=='test').sum():,}")

# ── MERGE ELIGIBILITIES ───────────────────────────────────────
print("\n  Merging eligibility text...")
elig_clean = eligibilities.drop_duplicates(subset='nct_id').copy()
if 'criteria' in elig_clean.columns:
    elig_clean['criteria'] = elig_clean['criteria'].fillna('').astype(str)
    elig_clean['eligibility_length']      = elig_clean['criteria'].str.len()
    elig_clean['criteria_line_count']     = elig_clean['criteria'].str.count('\n')
df = df.merge(elig_clean, on='nct_id', how='left')

# ── MERGE DESIGNS ─────────────────────────────────────────────
df = df.merge(designs, on='nct_id', how='left')

# ── MERGE SPONSORS ────────────────────────────────────────────
if len(sponsors) > 0:
    df = df.merge(sponsors[['nct_id', 'agency_class']]
                  .rename(columns={'agency_class': 'sponsor_class'}),
                  on='nct_id', how='left')

# ── MERGE CONDITIONS ──────────────────────────────────────────
cond_col = 'downcase_name' if 'downcase_name' in conditions.columns else 'name'
cond_primary = conditions.drop_duplicates(subset='nct_id')[
    ['nct_id', cond_col]
].rename(columns={cond_col: 'primary_condition'})
df = df.merge(cond_primary, on='nct_id', how='left')

# ── SAVE ──────────────────────────────────────────────────────
out = os.path.join(OUTPUT_DIR, "trialformer_phase1.csv")
df.to_csv(out, index=False)

print("\n" + "=" * 60)
print("  PHASE 1 COMPLETE ✅")
print("=" * 60)
print(f"\n  Saved to:     {out}")
print(f"  Total trials: {len(df):,}")
print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
print(f"\n  Class distribution:")
print(f"    SUCCESS: {(df['label']==1).sum():,}  ({(df['label']==1).mean()*100:.1f}%)")
print(f"    FAILURE: {(df['label']==0).sum():,}  ({(df['label']==0).mean()*100:.1f}%)")
print(f"\n  Temporal split:")
print(f"    Train (≤2018): {(df['split']=='train').sum():,}")
print(f"    Test  (>2018): {(df['split']=='test').sum():,}")
print(f"\n  Eligibility text coverage:")
print(f"    {df['criteria'].notna().sum():,} trials have eligibility text")