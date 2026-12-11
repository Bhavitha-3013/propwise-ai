# data/

## raw/kc_house_data.csv
**House Sales in King County, USA** (Seattle area): 21,613 home sales, 21 columns,
sold between 2 May 2014 and 27 May 2015.

- Original: Kaggle, `harlfoxem/housesalesprediction`
  (https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), based on
  King County public sales records. Licence on Kaggle: CC0 (public domain).
- Same data on OpenML: dataset 42092 `house_sales` (https://www.openml.org/d/42092).
- The copy here was downloaded from a public GitHub mirror (see `ml/config.py`,
  `DATA_URL`) and matches the published statistics: 21,613 rows, mean price
  $540,088, median $450,000.
- SHA-256: `d0875baa0251b21d4bdc9d2ae940a4fe0bb6009824f23dd0e2a5b2bf04557b7e`

**Rule: files in `raw/` are never edited.** All cleaning happens in code, so every
step can be repeated and reviewed.

## processed/
Cleaned and feature-engineered data written by the Stage 2 pipeline. It is generated,
so it is not committed to git.
