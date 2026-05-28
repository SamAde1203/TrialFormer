# Data Instructions

## AACT Database Download

1. Visit: https://aact.ctti-clinicaltrials.org/downloads
2. Click Static Copy Downloads
3. Download the most recent pipe-delimited flat file export
4. Extract the ZIP into this folder: data/AACT/

## Tables Used by TrialFormer

| Table            | Purpose                                          |
|------------------|--------------------------------------------------|
| studies.txt      | Trial metadata, phase, status, enrollment        |
| designs.txt      | Randomisation, masking, arm count                |
| sponsors.txt     | Sponsor name and agency class                    |
| eligibilities.txt| Eligibility criteria text, age limits            |
| conditions.txt   | Primary condition names                          |
| interventions.txt| Intervention type (drug/biological filter)       |

## Notes
- AACT is publicly available and free of charge
- No individual participant data are included
- No ethical approval is required to use this dataset
- The export used in the published analysis is dated 28 May 2026
