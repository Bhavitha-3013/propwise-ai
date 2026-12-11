# Stage 1 EDA: key findings

Dataset: King County house sales, 21,613 sales (May 2014 to May 2015), 21 columns.
Full analysis and code: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). Charts: [`figures/`](figures/).

## 1. Data quality
- **No missing cells and no duplicate rows**, but there are *hidden* issues:
  - 13 homes with 0 bedrooms and 10 with 0 bathrooms: missing values in disguise. We'll impute them.
  - One **33-bedroom** house with 1,620 sq ft and 1.75 baths: almost certainly a typo for 3.
  - `yr_renovated = 0` means "never renovated" (96% of rows), not the year 0. It becomes a flag.
- **176 houses were sold more than once** in the year. If one sale ends up in training and
  another in the test set, the model can "remember" the house, which is **data leakage**. So we
  split **by house id**.
- `sqft_above + sqft_basement = sqft_living` on every row: perfectly collinear columns.

## 2. Target: price
- Mean $540K vs median $450K. Price is **heavily right-skewed** (skewness 4.0).
- `log(price)` is close to normal (skewness 0.4, straight Q-Q plot).
  **Decision: train on log(price)** and convert predictions back.

![](figures/01_price_distribution.png)

## 3. What moves price (Spearman correlation)
| Feature | ρ with price |
|---|---|
| grade (build quality) | 0.66 |
| sqft_living | 0.64 |
| sqft_living15 (neighbours' size) | 0.57 |
| bathrooms | 0.50 |
| lat (north vs south) | 0.46 |
| condition | 0.02 |

- Size vs price is a straight line on log-log axes: a **10% bigger home sells for about 8% more**.
- Each `grade` step from 6 upward adds about **30 to 40%** to the median price.
- **Waterfront** homes (163, under 1%) sell for **3.1x** the median. **View** 4 sells for 2.7x view 0.
- The age effect is **U-shaped**: new builds and pre-1940 homes both sell high, so a linear
  model needs help (age bins or tree models).

## 4. Location
- Median price by zip code ranges from **$235K to $1.89M (8x)**. The most expensive areas are
  Medina, Bellevue, Mercer Island and north-central Seattle.
- **Distance to downtown** correlates with price per sq ft at ρ = −0.63: about $375/sq ft
  within 4 km, and about $170/sq ft at 30 km or more.
- Raw longitude is nearly useless on its own (ρ 0.06), so location needs **engineered features**:
  distance to downtown, target-encoded zip code, and geo clusters.

![](figures/08_price_map.png)

## 5. Outliers
- The IQR rule flags 5.3% of homes on raw price, but only **1.5% on log price**. Most "outliers"
  are genuine luxury homes, and we keep them.
- **132 local outliers**: homes whose price per sq ft is more than 4 robust SDs away from their
  zip code's typical value (likely distressed or land-only sales). We'll test removing them from
  *training only*.

## 6. Time
- Spring has the most sales and slightly higher prices (median $477K in Apr 2015 vs $426K in
  Feb 2015). We'll add a `sale_month` feature.

## Stage 2 to-do list (from the EDA)
1. Fix the 33-bedroom typo; set 0 bedrooms/bathrooms to missing and impute them.
2. Grouped train/test split by `id` (`GroupShuffleSplit`), so no house is on both sides.
3. Target: `log1p(price)` with `TransformedTargetRegressor`.
4. New features: `house_age`, `was_renovated`, `years_since_renovation`, `has_basement`,
   `dist_to_downtown_km`, `sale_month`, and log of the area columns.
5. Out-of-fold **target encoding** for `zipcode`.
6. For linear models, drop collinear columns (`sqft_above`, `sqft_basement`) and use Ridge/Lasso.
7. Report MAE, RMSE, R² **and MAPE**, because RMSE is dominated by the most expensive homes.
