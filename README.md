# Linear Regression

Class notes, worked examples, and an assignment for the **Linear Regression** module of the Supervised Learning section (Data Science CH07, Machine Learning). Sessions ran from 1 to 15 July 2026, in a morning and an evening cohort.

The main example predicts annual salaries from job and candidate attributes. Regularization (Lasso, Ridge, ElasticNet) is shown on scikit-learn's California Housing dataset and on synthetic data.

## Folder structure

```
Linear Regression/
├── data/
│   └── job_salary_prediction_dataset.csv   # 250,000 rows, 10 columns
├── notebooks/
│   ├── regression_notes.ipynb              # Consolidated reference notes
│   ├── ml_morning.ipynb                    # Morning class sessions (dated)
│   └── ml_evening.ipynb                    # Evening class sessions (dated)
├── assignments/
│   └── Job_Salary_EDA_Hypothesis_Testing_Assignment.docx
└── README.md
```

## Notebooks

| Notebook | What it covers |
|---|---|
| `regression_notes.ipynb` | Clean reference version of the module: intro to ML and types of learning, the full salary-prediction workflow, VIF/multicollinearity, and regularization (Lasso, Ridge, ElasticNet). Start here. |
| `ml_morning.ipynb` | Morning class, session by session (1, 2, 7, 8 and 14 July). |
| `ml_evening.ipynb` | Evening class, session by session (6, 7, 8, 13, 14 and 15 July). Includes regression assumptions and the evaluation metrics (MAE, MSE, RMSE, R²). |

### Topics covered

- **Introduction to machine learning:** supervised and unsupervised learning, common algorithms, recommended ML project folder structure
- **Simple and multiple linear regression:** the line of best fit, computing coefficients by hand on small examples
- **Assumptions of linear regression:** linearity, independence, homoscedasticity, normality of residuals, no multicollinearity
- **Multicollinearity checks:** correlation heatmaps and Variance Inflation Factor (VIF) with `statsmodels`
- **Encoding categorical features:** `OneHotEncoder`, `OrdinalEncoder`, `pd.get_dummies`, fitted on the training split only to avoid data leakage
- **Evaluation metrics:** MAE, MSE, RMSE, R²
- **Regularization:** Lasso (L1) and its use for feature selection, Ridge (L2), and ElasticNet (L1 + L2)

### Salary prediction workflow

The notebooks build the salary model in these steps:

1. Load libraries and the dataset
2. Inspect the data and run EDA
3. Separate the features (`X`) from the target (`salary`)
4. Check for multicollinearity (correlation matrix and VIF)
5. Split into train and test sets (80/20, `random_state=42`)
6. Encode categorical columns
7. Train a `LinearRegression` model
8. Make predictions on the test set
9. Evaluate with MAE, MSE, RMSE and R²

## Dataset

`data/job_salary_prediction_dataset.csv` has 250,000 rows: 9 features and 1 target.

| Column | Type | Description |
|---|---|---|
| `job_title` | Categorical | Job role (12 categories, e.g. Data Scientist, DevOps Engineer) |
| `experience_years` | Numeric | Years of professional experience |
| `education_level` | Ordinal | High School, Diploma, Bachelor, Master, PhD |
| `skills_count` | Numeric | Number of professional skills listed |
| `industry` | Categorical | Industry sector (10 categories) |
| `company_size` | Ordinal | Startup, Small, Medium, Large, Enterprise |
| `location` | Categorical | Country or region (10 categories, including Remote) |
| `remote_work` | Categorical | No, Hybrid, Yes |
| `certifications` | Numeric | Number of certifications held |
| `salary` | Numeric, **target** | Annual salary |

## Assignment

`assignments/Job_Salary_EDA_Hypothesis_Testing_Assignment.docx` uses the salary dataset and has two parts:

- **Part A: Exploratory Data Analysis.** Univariate, bivariate and multivariate visualizations, plus outlier detection. Students choose each chart type and justify the choice.
- **Part B: Hypothesis Testing.** Test whether each feature is related to salary (correlation tests for numeric features, group-comparison tests for categorical ones), check the assumptions behind each test, fit a combined model, and rank the features by strength of relationship.

Submit a single notebook or report, organized by question number.

## Setup

The notebooks use Python 3 with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels jupyter
```

A virtual environment, `mlenv`, is kept at the `Machine Learning/` root and can be used instead:

```bash
source "../../mlenv/bin/activate"
jupyter notebook notebooks/
```

> **Note on file paths:** The notebooks load the CSV with an absolute path on the instructor's machine (`/Users/luxdevhq/Desktop/...`). On another machine, change it to a relative path, for example:
>
> ```python
> salary_df = pd.read_csv("../data/job_salary_prediction_dataset.csv")
> ```

## Related modules

- `../Classification/`: logistic regression, SVC and other classifiers
- `../../Life Expectancy/`
- `../../Unsupervised learning/`
