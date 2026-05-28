# ── DIAGNOSTIC SCRIPT — run this first ───────────────────────
import pandas as pd
import os

DATA_DIR = r"C:\Users\samoa\Downloads\TrialFormer\data\aact_files"

studies = pd.read_csv(
    os.path.join(DATA_DIR, "studies.txt"),
    sep="|", low_memory=False,
    usecols=["nct_id", "overall_status", "phase", "study_type"]
)

print("=== UNIQUE PHASE VALUES ===")
print(studies['phase'].value_counts().head(20).to_string())

print("\n=== UNIQUE OVERALL_STATUS VALUES ===")
print(studies['overall_status'].value_counts().head(20).to_string())

print("\n=== UNIQUE STUDY_TYPE VALUES ===")
print(studies['study_type'].value_counts().head(10).to_string())