# Bahrain Monthly Rent Prediction

## Project Description

The Bahrain Monthly Rent Prediction project aims to predict the monthly rent (in BHD) of residential property listings in Bahrain, as part of a Kaggle competition for the data science bootcamp (Project 3).

The goal is to build a regression model that predicts the monthly rent of a property listing based on its characteristics, such as property type, size, location and listing details. Models are evaluated using **Mean Absolute Error (MAE)**, the competition metric, which measures the average difference, in BHD, between predicted and actual rents.

The project follows three stages, each documented in its own notebook:

1. **Data Cleaning:** Checking whether the data can be trusted and fixing values that are clearly invalid.
2. **Exploratory Data Analysis (EDA):** Understanding what the data shows about rent and how the features relate to each other.
3. **Modelling:** Building and comparing models step by step, starting from a simple baseline.

## Data

| File | Rows | Description |
|---|---:|---|
| `train.csv` | 27,763 | Listings with their monthly rent (target: `rent`) |
| `test.csv` | 6,941 | Listings without rent, used for the Kaggle submission |
| `sample_submission.csv` | 6,941 | Submission format (`Property_id`, `rent`) |

The data includes property characteristics (`property_type`, `area_sqm`, `bedrooms`, `bathrooms`), location (`governorate`, `city`, `area`, `location`, `location_full`, `latitude`, `longitude`), rental conditions (`furnished`, `include_w_e`), listing information (agency, agent and listing indicators), dates and listing text (`title`, `description`, `amenities`).

## Approach

### 1. Data Cleaning (`Data_Cleaning.ipynb`)

- Checked for missing values, duplicates, invalid values and consistency between the training and test data. No duplicate listings were found.
- Removed the four columns that were completely empty, and kept all rows in both files (every test listing is needed for the submission).
- Replaced unreliable property areas (20 m² or less, including 202 training listings recorded as exactly 1 m²) with missing values rather than deleting the listings.
- Standardised inconsistent agency names, recovered some missing `furnished` values from the listing text, and converted the date columns to datetime.

### 2. Exploratory Data Analysis (`EDA.ipynb`)

Key findings that shaped the modelling:

- **Rent is strongly right-skewed:** Median 450 BHD, maximum 25,000 BHD. The highest rents mostly belong to genuine whole-building and luxury listings, so they were kept.
- **Missing values follow a structure:** Listings fall into three record groups with different sets of recorded columns, so missing values are not random and cannot simply be filled from other columns.
- **Location columns are nested:** `governorate` contains `city`, which contains `location_full`. `location_full` is the most complete and consistent location column, and the coordinates mark each area rather than individual properties.
- **Listing text contains useful information:** Within both apartments and villas, listings mentioning features such as sea views, private pools or maid's rooms have higher median rents.

### 3. Modelling (`Modelling.ipynb`)

Experiments were run one change at a time, using the same 75/25 validation split throughout and five-fold cross-validation from Experiment 3 onwards, so that results could be compared fairly (the experiment log explains the two cross-validation setups used).

The main steps were:

- **Linear Regression baseline:** Using `property_type` and `area_sqm`.
- **Adding EDA-informed features:** Such as room counts, rental conditions, location and agency.
- **Log-transforming the target and property area together:** This gave the largest single improvement.
- **Feature engineering:** Keyword flags from the listing text, and missing coordinates filled from `location_full`.
- **Tree-based models:** Decision Tree and Random Forest, once Linear Regression stopped improving. Gradient Boosting was planned but not completed before the deadline.

Each experiment is summarised in the [Experiment Log](experiment_log.md).

## Results

| Model | Validation MAE (BHD) | Kaggle MAE (BHD) |
|---|---:|---:|
| Baseline – Linear Regression (2 features) | 179.13 | 181.27 |
| Best Linear Regression (Experiment 14a) | 112.21 | 111.64 |
| **Final – Random Forest (Experiment 16)** | **104.27** | **102.26** |

The final Random Forest reduced the Kaggle MAE by about 79 BHD compared with the baseline.

## Repository Structure

```text
├── README.md
├── experiment_log.md
├── train_clean.csv                (created by Data_Cleaning.ipynb; used from Experiment 2 onwards)
├── test_clean.csv                 (created by Data_Cleaning.ipynb; used from Experiment 2 onwards)
├── data/                          (not included in the repository – see below)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── notebooks/
│   ├── Data_Cleaning.ipynb
│   ├── EDA.ipynb
│   ├── Modelling.ipynb
│   └── myutils.py                 (course helper function `evaluate_skewness`, used in Modelling)
└── submissions/
    ├── Kaggle submission files
    ├── train_clean_baseline.csv   (earlier cleaned version, used for the Experiment 1 baseline)
    └── test_clean_baseline.csv    (earlier cleaned version, used for the Experiment 1 baseline)
```

The cleaning notebook was updated after the EDA, so the baseline (Experiment 1) was built on an earlier version of the cleaned data, kept in `submissions/`. All later experiments use the updated cleaned files in the main folder.

The data files are not included in the repository because of their size. The original files are available from the competition's Kaggle page.

## How to Run

1. Download the competition files from Kaggle and place them in a `data/` folder at the top level of the repository.
2. Run the notebooks in order: `Data_Cleaning.ipynb` (which saves `train_clean.csv` and `test_clean.csv` to the main project folder), then `EDA.ipynb`, then `Modelling.ipynb`. `Modelling.ipynb` imports `myutils.py`, so the two files need to stay in the same folder.
3. The grid searches and the Random Forest can take several minutes and use a lot of memory. If the notebook runs out of memory, reduce `n_jobs` (for example, from `-1` to `2`).

**Libraries:** pandas, NumPy, Matplotlib, seaborn, Plotly (interactive map in the EDA) and scikit-learn.

## Possible Improvements

- Testing Gradient Boosting, and tuning the Random Forest's hyperparameters.
- Testing whether tree-based models can use the coordinates in place of the location categories.