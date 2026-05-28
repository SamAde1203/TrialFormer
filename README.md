# TrialFormer

> **A Representation Learning Framework for Predicting Structural Success Signals in Clinical Trial Design**

[![Python 3.x](https://img.shields.io/badge/python-3.x-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: AACT](https://img.shields.io/badge/Data-ClinicalTrials.gov%20AACT-orange.svg)](https://aact.ctti-clinicaltrials.org)
[![Status: Under Review](https://img.shields.io/badge/Status-Under%20Review-yellow.svg)]()

---

## Overview

TrialFormer is a multimodal machine learning framework that identifies **structural
success signals** in clinical trial design using publicly available registry metadata
from ClinicalTrials.gov (AACT).

> IMPORTANT: TrialFormer predicts structural administrative completion probability,
> NOT drug efficacy. A high score does not mean the drug works. It means the trial
> design exhibits features historically associated with completion.

**Core question:** Can we look at how a clinical trial is designed and predict
whether it will complete? Based on 78,661 real trials, our answer is:
yes, partially and meaningfully.

---

## Key Results

| Model               | AUC (Temporal) | Brier  | Domain Holdout AUC |
|---------------------|----------------|--------|--------------------|
| Naive Baseline      | 0.500          | 0.238  | --                 |
| Logistic Regression | 0.819          | 0.178  | 0.698              |
| Random Forest       | 0.866          | 0.128  | 0.987 (inflated)   |
| XGBoost             | 0.874          | 0.119  | 0.883              |

### Ablation

| Condition                  | AUC   | Delta AUC |
|----------------------------|-------|-----------|
| Full Model (29 features)   | 0.876 | --        |
| Remove enrollment features | 0.647 | -0.229    |
| Remove design features     | 0.861 | -0.015    |
| Shuffled labels (null)     | 0.520 | -0.356    |

### Generalisation
- 10% training data (n=6,190): AUC = 0.862 -- 98.1% of full performance
- Sponsor holdout: AUC 0.763 (industry) to 0.883 (federal)
- Phase holdout:   AUC 0.782 (Phase 3)  to 0.833 (Phase 2)

---

## Repository Structure

```
TrialFormer/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   └── README.md              # AACT download instructions
├── scripts/
│   ├── trialformer_phase1_extract.py
│   ├── trialformer_phase2_features.py
│   ├── trialformer_phase3_baseline.py
│   ├── trialformer_phase4_ablation.py
│   └── trialformer_phase5_generalisation.py
└── output/
    ├── results_baseline.csv
    ├── results_ablation.csv
    ├── results_size_sensitivity.csv
    ├── results_sponsor_holdout.csv
    └── plots/
        ├── Figure1_ROC_Curves.png
        ├── Figure2_Calibration.png
        ├── Figure3_Feature_Importance.png
        ├── Figure4_Ablation.png
        ├── Figure5_LearningCurve.png
        └── Figure6_HoldoutTests.png
```

---

## Installation

```bash
git clone https://github.com/SamAde1203/TrialFormer.git
cd TrialFormer
pip install -r requirements.txt
```

---

## Data

1. Go to: https://aact.ctti-clinicaltrials.org/downloads
2. Download the Static Copy (pipe-delimited flat files)
3. Extract to: C:\Users\samoa\Downloads\TrialFormer\AACT\

---

## Running the Pipeline

```bash
python scripts/trialformer_phase1_extract.py
python scripts/trialformer_phase2_features.py
python scripts/trialformer_phase3_baseline.py
python scripts/trialformer_phase4_ablation.py
python scripts/trialformer_phase5_generalisation.py
```

All scripts use random seed = 42 for full reproducibility.

---

## Feature Architecture

29 numeric features across 4 modality groups:

| Group              | N Features | Examples                                      |
|--------------------|------------|-----------------------------------------------|
| Structured Protocol| 11         | log_enrollment, phase_encoded, masking_level  |
| Eligibility Text   | 14         | word_count, inc_exc_ratio, complexity_score   |
| Therapeutic Domain |  8         | oncology, cardiology, neuro-psychiatric       |
| Sponsor            |  1         | is_industry                                   |

---

## Citation

```bibtex
@article{adeyemi2026trialformer,
  title   = {TrialFormer: A Representation Learning Framework for Predicting
             Structural Success Signals in Clinical Trial Design},
  author  = {Adeyemi, Samuel},
  journal = {npj Digital Medicine},
  year    = {2026},
  note    = {Under Review}
}
```

---

## Ethics and Limitations

- Predicts administrative structural completion, NOT drug efficacy
- Not suitable for regulatory decision-making or participant selection
- All data are publicly registered metadata -- no participant data used
- No ethical approval required

---

## License

MIT License -- see LICENSE for details.

---

## Acknowledgements

Data provided by CTTI via the AACT database.
ClinicalTrials.gov is a service of the U.S. National Institutes of Health.

To God be all the glory.
