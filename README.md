# Machine Learning-Based Detection of Fee-Related Consumer Financial Complaints

## Assignment 1: Problem, Dataset and Preprocessing

This project explores whether machine learning can identify fee-related credit card complaints using structured consumer complaint data. The intended beneficiaries are consumer protection organizations and financial institutions. Assignment 1 covers exploratory data analysis (EDA), preprocessing and majority-class baseline evaluation.

## Group Members

| Name | Roll Number |
| --- | --- |
| Irtaza | F2024376326 |
| Jazib Ali | F2024376068 |
| Khyzer Shahzad | F2024376249 |

## Dataset

- **Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- **Filters:** Credit card; Date received from January 1 through June 30, 2025 (inclusive).
- **Raw dataset:** 43,317 records, 15 columns, 60,641 missing entries and no duplicate rows.
- **Task:** Binary classification.
- **Target:** `fee_related` = 1 when `Issue` is `Fees or interest`, and 0 otherwise.

The target represents the recorded complaint category, not proof of an unfair or illegal charge. The database is publicly accessible; exact reuse terms have not been independently verified. The raw CSV is not included in the submission package. A fresh download may differ from the original snapshot.

## Research Questions

1. Does class weighting improve minority-class recall?
2. Does adding temporal features improve minority-class F1-score?
3. Which input features are most useful for detecting fee-related complaints?

These questions will be tested in Assignment 2.

## Preprocessing

1. Check duplicates, missing values, numerical and categorical distributions, IQR outliers, correlations and class balance.
2. Create the binary target and derive calendar features from `Date received`.
3. Select eight predictors: Sub-product, Company, State, Submitted via, Month, Day, Day_of_Week and Is_Weekend. Remove redundant Week_of_Year, identifiers, sparse or constant fields, issue labels and post-submission response fields.
4. Split the data using a stratified 80:20 train-test split with `random_state=42`.
5. Fit categorical imputation (`Unknown`), one-hot encoding, numerical median imputation and standardization on training data only. Apply the fitted transformations to test data. Keep the binary weekend feature unscaled and retain valid calendar observations flagged by IQR.
6. Calculate balanced training class weights (class 0: 0.5498; class 1: 5.5233) for future experiments. No resampling or class-weighted predictive training was performed.
7. Export the processed datasets and evaluate a `DummyClassifier(strategy='most_frequent')` baseline.

**Leakage limitation:** Issue and Sub-issue are excluded from the predictors, as are post-submission response fields. Learned preprocessing transformations use training data only. Initial EDA and feature selection used the full dataset; data-dependent selection should be rechecked using training data in Assignment 2.

## Results

| Property | Training | Testing |
| --- | ---: | ---: |
| Records | 34,653 | 8,664 |
| Class 0 | 31,516 | 7,880 |
| Class 1 | 3,137 | 784 |
| Input features | 438 | 438 |
| Columns including target | 439 | 439 |
| Missing entries | 0 | 0 |

Overall, 3,921 complaints (9.05%) are fee-related and 39,396 (90.95%) are not.

| Majority-class baseline metric | Test result |
| --- | ---: |
| Accuracy | 90.95% |
| Minority precision | 0.00 |
| Minority recall | 0.00 |
| Minority F1-score | 0.00 |
| True negatives / false positives | 7,880 / 0 |
| False negatives / true positives | 784 / 0 |

The baseline predicts only the majority class. Its high accuracy does not indicate successful fee-related complaint detection.

## Repository Files

| File | Description |
| --- | --- |
| `Assignment_1.ipynb` | EDA, preprocessing and baseline evaluation |
| `processed_train.csv` | Processed training data |
| `processed_test.csv` | Processed testing data |
| `Project_Proposal.pdf` | Project proposal |
| `Report.pdf` | IEEE-format report |
| `README.md` | Project documentation |

## Software and Dependencies

The notebook was developed in Google Colab using Python 3. The exact original Python and package versions were not recorded. Use scikit-learn 1.2 or newer because the notebook uses `OneHotEncoder(sparse_output=False)`.

For a local Jupyter environment, install the dependencies:

```bash
pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2" joblib notebook
```

## How to Run

1. Open `Assignment_1.ipynb` in Google Colab or Jupyter Notebook.
2. Download the CFPB data using the filters above. Export the same 15 columns as the original dataset, without the optional complaint narrative field. Use the original snapshot if available for exact reproduction.
3. Save the raw CSV as `complaints-2026-12-13_08_32.csv` in the notebook's working directory (upload it to the Colab session if using Colab). Alternatively, update the `pd.read_csv()` path to match your file.
4. In Colab, select **Runtime > Run all**. In Jupyter, run all cells in order.
5. Check the printed Python and scikit-learn versions, dataset dimensions, missing values, class counts and baseline results.
6. Download or save the generated `processed_train.csv`, `processed_test.csv`, `preprocessor.pkl`, seven analysis PNGs and `Assignment_1_Practical.zip`.

Exact results depend on the original data snapshot and software environment. The corrected notebook has not been fully rerun end to end, so verify its outputs before submission.


## Accessing Processed Datasets

Extract `processed_datasets.zip` to obtain
`processed_train.csv` and `processed_test.csv`.

The datasets are compressed to comply with
GitHub's browser upload size limit.

## Limitations and Next Steps

The dataset covers six months and uses structured metadata rather than complaint narratives. Class imbalance and possible reporting biases limit interpretation. Assignment 2 will compare predictive models, evaluate class weighting and temporal features, and examine feature importance using minority-class recall and F1-score.
