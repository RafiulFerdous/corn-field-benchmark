# Bangladesh seasonal corn field set (BD-SC)

> Cross-country field test. This is not a new headline result and it does
> not replace the CD&S zero-shot evaluation.

## Source

- Mendeley Data: https://data.mendeley.com/datasets/vy629dngm8/1
- DOI: 10.17632/vy629dngm8.1 (CC BY 4.0)
- Site: Gurudaspur, Natore, Rajshahi, Bangladesh
- Citation: Ahmad, M. H. (2025). Seasonal Corn Leaf Disease Dataset: A Multi-Year Collection for Robust Analysis. Mendeley Data, V1.

## Files and labels

- Images: 2943 original field images (no augmented copies).
- Known for the frozen model: gray leaf spot 1497, common rust 129, healthy 1038.
- Unknown: bacterial leaf streak 190, MCMV 89.
- `common_rust` and `healthy` are model classes, so this set for the first
  time tests them outside the lab. NLB is absent from this field set.
- Storage cache: long side 1024 px, JPEG q=95.
  SHA-256 and pHash below are computed on the original member bytes,
  not on the cache.
- Preprocessing control: replaying the CD&S headline through this same
  1024 px cache gives 50.88% full / 56.86% restricted versus 50.98% /
  56.86% on originals (delta -0.10 pp / 0.00 pp).

## Leakage audit

- Exact SHA-256 matches with the 4,188 training images: 0
- pHash matches (Hamming <= 10) with training: 1
- Exact SHA-256 matches with CD&S: 0
- pHash matches (Hamming <= 10) with CD&S: 0
- BD-SC internal near-duplicate pairs: 1168

## Caveat

- The public archive lists MD Hasan Ahmad as contributor, the same lead
  name as the CD&S work. It is a different country, site, season and
  disease set, but it is not a fully independent third-party collection.
- All labels are the dataset authors' field labels, not re-annotated here.

## Reproduction

```powershell
python src/download_external_bd.py
python src/evaluate_external_bd.py --folds 5
```
