# Housing-ML

Exploratory data analysis and machine learning pipeline for predicting median house values using the California housing census dataset.

## About the Dataset

The dataset contains **20,640 census block groups** from the 1990 California census with the following features:

| Feature | Description |
|---------|-------------|
| `longitude` / `latitude` | Geographic coordinates of the block group |
| `housing_median_age` | Median age of houses in the block |
| `total_rooms` | Total number of rooms in the block |
| `total_bedrooms` | Total number of bedrooms in the block |
| `population` | Total population of the block |
| `households` | Total number of households in the block |
| `median_income` | Median income of households (in $10,000s) |
| `ocean_proximity` | Categorical — proximity to the ocean |
| `median_house_value` | **Target variable** — median house value ($) |

## Project Structure

```
Housing-ML/
├── housing.csv            # Raw dataset (20,640 rows x 10 columns)
├── housing_eda.ipynb      # Exploratory data analysis notebook
└── README.md
```

## Exploratory Data Analysis

The EDA notebook covers:

1. **Data Quality Assessment** — Missing value analysis, data types, descriptive statistics
2. **Univariate Analysis** — Distributions, outlier detection (IQR method), capped value investigation
3. **Bivariate & Correlation Analysis** — Pearson correlation heatmap, scatter plots, multicollinearity detection
4. **Geographic/Spatial Analysis** — Maps of house values, income, and population across California
5. **Feature Engineering** — Per-household ratios (`rooms_per_household`, `bedrooms_per_room`, `people_per_household`)
6. **Statistical Testing** — One-way ANOVA, effect sizes (eta-squared), log transformation analysis

### Key Findings

- **Median income** is the strongest predictor of house values (r = 0.69)
- **Ocean proximity** significantly affects house prices (ANOVA p < 0.001)
- Severe **multicollinearity** among count features — per-household ratios are more informative
- Target variable is **capped at $500,001** (~5% of data)
- `total_bedrooms` has ~1% missing values
- **Log transformation** of the target reduces skewness and improves normality

## Setup

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install pandas numpy matplotlib seaborn scipy
```

Then open `housing_eda.ipynb` in Jupyter or VS Code and run all cells.

## Modeling Recommendations

- Impute `total_bedrooms` using median or regression-based methods
- Remove or handle capped values in `median_house_value`
- One-hot encode `ocean_proximity`
- Use stratified train-test split on income categories
- Consider log-transforming the target for linear models
- Tree-based models (Random Forest, XGBoost) handle non-linearity naturally
