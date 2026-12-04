# CD&S external test set

Independent field images from Purdue University's Agronomy Center for
Research and Education (ACRE), collected in July 2020 with a handheld phone.

## Source

- OSF: https://osf.io/s6ru5/
- Paper: https://arxiv.org/abs/2110.12084
- Citation: Ahmad, A., Saraswat, D., El Gamal, A., & Johal, G. (2021). CD&S Dataset: Handheld Imagery Dataset Acquired Under Field Conditions for Corn Disease Identification and Severity Estimation. arXiv:2110.12084.
- License: The OSF project does not expose an explicit license field. Cite the CD&S paper; use for non-commercial research and verify terms with the authors before redistribution.

## Files and labels

- Images: 1571 (raw field images only; augmented backgrounds excluded)
- Classes: GLS 523, NLB 497, NLS 551
- Mapping: `gls` -> `gray_leaf_spot` (class 0), `nlb` -> `northern_leaf_blight` (class 3),
  `nls` -> `northern_leaf_spot` (class -1, unknown/open-set).
- The model has four classes; CD&S contains no `common_rust` or `healthy` images.
  A prediction of either class is therefore an error in closed-set evaluation.
- The original CD&S `train` and `test` folders are both used because the model
  is frozen and no CD&S image participates in fitting or model selection.
- The paper reports 1,597 raw images; this public OSF copy contains 1,571.
- A few JPEGs emit libjpeg "extraneous bytes" warnings but decode correctly.

## Leakage audit

- Exact SHA-256 matches with the training set: 0
- Perceptual-hash matches (Hamming <= 8): 0
- CD&S internal near-duplicate pairs (Hamming <= 8): 7

See `leakage_report.json` for every match.

## Reproduction

```powershell
python src/download_external.py
python src/build_external_manifest.py
python src/evaluate_external.py --folds 5
```
