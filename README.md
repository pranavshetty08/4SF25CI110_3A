# Milestone 2 — Google Play Store EDA and Feature Engineering

This project examines how app reach, user feedback, pricing, and update recency vary across a historical sample of Google Play Store listings. It audits the original data, visualizes patterns, and creates ten features for comparing listings.

## 1. Dataset and variables

The [instructor-listed Google Play Store CSV](https://github.com/krishnaik06/playstore-Dataset/blob/main/googleplaystore.csv) is bundled unchanged as [googleplaystore.csv](googleplaystore.csv). It contains **10,841 rows × 13 columns** and occupies **7,619,474 bytes** of deep Pandas memory after loading, including the index. The original file occupies **1,360,155 bytes** on disk. Its SHA-256 is `3e438f48161961933d26e99a8d9fc8ed79edfaa9fb34f8838e1ab4ec7a9fab91`.

| Original attributes | Meaning |
| --- | --- |
| App, Category, Genres | Display title, broad store category, and detailed genre tags |
| Rating, Reviews | Aggregate user rating on a 1–5 scale and cumulative review count |
| Installs | Reported lower bound of the install tier, for example `100,000+` |
| Type, Price | Free or Paid classification and listed dollar price |
| Size | Download size where a numeric value is supplied |
| Content Rating | Store audience classification |
| Last Updated | Most recent recorded update date for the listing |
| Current Ver, Android Ver | App version and Android compatibility text |

The [raw audit](raw_audit.csv) lists each column’s inferred type, missing count and percentage, and distinct count. The [run log](run_log.txt) records the first five rows and the detected invalid record.

## 2. Cleaning and verification

| Check | Finding and treatment |
| --- | --- |
| Missing entries | The raw CSV has 1,474 missing ratings, 8 missing current versions, 3 missing Android versions, 1 missing pricing type, and 1 missing content rating. One missing type was recoverable from a zero price. Remaining unknown ratings and versions were preserved. |
| Exact duplicates | Removed 483 duplicate rows. Leaving them in would count repeated listings multiple times in frequencies and comparisons. |
| Shared titles | Kept 698 additional records sharing a title because the CSV has no package identifier and rows can differ. A sensitivity check using the first record per title preserved the overall free/paid install medians. |
| Invalid record | Dropped one misaligned record with category `1.9`, rating `19.0`, reviews `3.0M`, and installs `Free`. Multiple unrelated fields were displaced, so guessing the intended values would be unreliable. |
| Types and units | Parsed dates explicitly, converted counts to integers, stripped dollar signs, standardized text whitespace, and normalized size to decimal MB using 1 k = 0.001 MB. |
| Device-dependent sizes | The raw CSV contains 1,695 `Varies with device` values. After cleaning, 1,526 sizes remain unknown. A fixed size would misrepresent those listings. |
| Outliers | Applied 1.5×IQR fences to observed numeric values. Kept valid extremes. The price fence collapses to zero because the first and third quartiles are both zero. In this case it separates the 765 paid listings from free ones. |

The cleaned dataset has **10,357 rows × 13 columns**. It has 33 categories, two pricing types, and 1,465 missing ratings. The script verifies valid rating ranges, nonnegative prices and counts, and positive observed sizes. See the [cleaned audit](cleaned_audit.csv), [missingness chart](00_missingness.png), and [outlier audit](outlier_audit.csv).

## 3. EDA findings

| # | Observation | Evidence |
| --- | --- | --- |
| 1 | Ratings concentrate near the high end. The median is 4.3, with the middle half between 4.0 and 4.5 across 8,892 rated records. | [Distributions](01_distributions.png), [numeric summary](numeric_summary.csv) |
| 2 | Review volume is strongly right-skewed. The median is 1,680 reviews, the mean is about 405,905, and the maximum is 78.2 million. The raw IQR flags 1,870 entries. | [Numeric summary](numeric_summary.csv), [outlier audit](outlier_audit.csv) |
| 3 | The typical listing with a known size is 13 MB, and the middle half falls between 4.7 and 29 MB. The 582 entries above the 65.45 MB upper fence were retained. | [Distributions](01_distributions.png), [outlier audit](outlier_audit.csv) |
| 4 | Family is the most represented category, with 1,943 listings, followed by Game with 1,121 and Tools with 843. The CSV is unevenly distributed across categories. | [Category chart](02_categories_and_ratings.png), [category summary](category_summary.csv) |
| 5 | The free median install floor is 100,000 versus 1,000 for paid listings. The direction and both medians persist after retaining only the first row per app title. | [Type summary](type_summary.csv), [run log](run_log.txt) |
| 6 | Observed paid ratings have a 4.4 median versus 4.3 for free listings. Rating coverage is 80.13% for paid and 86.31% for free, so the medians describe the rated subsets. | [Rating box plots](02_categories_and_ratings.png), [type summary](type_summary.csv) |
| 7 | Install floors and review counts have a strong rank association (Spearman ρ = 0.971). The vertical bands in the scatter plot reflect the discrete install tiers. | [Scatter plot](03_installs_reviews.png), [correlations](04_correlations.png) |
| 8 | Rating and reported install floors show little rank association (ρ = 0.063). Rating is also weakly associated with review count (ρ = 0.150). | [Correlation matrix](spearman.csv) |
| 9 | Among categories with at least 20 records per pricing group, Games have a free/paid median install-floor gap of 5 million versus 10,000. In Medical, the medians are 5,000 versus 1,000. The price-type gap varies by category. | [Subgroup chart](05_category_type_installs.png), [subgroup summary](category_type_summary.csv) |
| 10 | Longer time since the latest update is associated with lower install tiers (ρ = −0.379) and fewer reviews (ρ = −0.383). This snapshot cannot establish the direction of causation. | [Correlation heatmap](04_correlations.png) |
| 11 | July 2018 holds the largest count of last-recorded updates (2,653 listings). Each row contributes only its latest recorded update, so the monthly counts describe the snapshot’s recency profile. | [Update chart](06_last_update.png), [monthly summary](update_month_summary.csv) |

The [categorical summary](categorical_summary.csv) reports coverage, cardinality, modes, and mode frequencies for category, price type, content rating, genre, and Android compatibility.

## 4. Engineered features

| Feature | Calculation and purpose | Missing |
| --- | --- | ---: |
| `update_age_days` | Days from last update to the fixed historical reference of 1 September 2018. Measures maintenance recency. | 0 |
| `update_month` | Calendar month (1–12). Supports grouping by update season. | 0 |
| `updated_on_weekend` | Saturday/Sunday flag. Supports examining weekly release timing. | 0 |
| `log_installs_floor` | Natural log of one plus the reported install floor. Compresses reach across tiers and preserves zero. | 0 |
| `log_review_count` | Natural log of one plus review count. Compresses the long review-count tail. | 0 |
| `reviews_per_1000_reported_installs` | Reviews ÷ reported install floor × 1,000. Rough feedback intensity per reported tier floor. | 15 |
| `price_band` | Free, up to $1, over $1 through $5, or over $5. Enables pricing segment comparisons. | 0 |
| `size_band` | Up to 10 MB, over 10 through 30 MB, or over 30 MB. Enables comparisons by download burden. | 1,526 |
| `genre_count` | Count of semicolon-delimited genre tags. Distinguishes single-genre and multi-genre listings. | 0 |
| `android_min_major` | Android major version extracted from explicit “and up” requirements. Supports compatibility comparisons. | 1,243 |

The [feature validation table](feature_validation.csv) records Pandas dtypes, distinct counts and null rates. Assertions check date ranges, the weekend Boolean, numeric ranges, positive-denominator handling, free price-band membership, and propagation of missing size or unspecified Android minimums. CSV stores values as text, so reload with `parse_dates=["last_updated"]` and apply the validation dtypes when needed.

All features use listing fields or a fixed reference date. The project is descriptive. For future prediction, compute features from data available at prediction time and group repeated app identities across splits where possible. For an installs target, exclude install-derived features and check the observation time of review counts and ratings. For a rating target, exclude the rating itself and establish that any engagement predictors were observed before the target window. Raw and log forms are available for interpretation and plotting. Select one representation per signal where redundancy matters.

## 5. Reproduce the analysis

Use Python 3.11 or 3.12 and run from the repository folder.

```bash
python -m pip install -r requirements.txt
python analysis.py > run_log.txt
```

The repository includes seven charts and the audit and summary tables. The [processed CSV](googleplaystore_processed.csv) has **10,357 rows × 23 columns**. The source CSV stays unchanged. Both CSVs are under 2 MB.

## Conclusion and limitations

Reach and review volume move closely together, while aggregate rating has little rank association with reach. Free listings attain higher median install tiers in this sample, and the size of the gap varies by category. The engineered variables make it easier to compare maintenance recency, compatibility, pricing, and feedback intensity across listings. Installs are tier floors, so the review-to-install feature is an approximation and may exceed 1,000 when the actual denominator is larger than the displayed floor. A subgroup median can also fall between reported tiers. Current marketplace conditions, individual app histories, and causal effects require other data. Missing ratings and sizes and repeated titles may affect comparisons.

## GitHub submission

Extract the project and place the contents of this folder at the root of a **public** GitHub repository. Use your exact `USN_SECTION` for the repository name. Include the script, both CSVs, README, requirements, and results. Verify the repository URL in a signed-out browser and confirm that both CSVs can be downloaded before submitting the URL.
