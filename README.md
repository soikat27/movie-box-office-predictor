# Movie Box Office Predictor

End-to-end analysis of **what drives movie box office success**. We start from a **1M-row** [IMDB + TMDB metadata dataset](https://www.kaggle.com/datasets/shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m/data), clean it down to **~7,200 commercially released films** (1990 onward), engineer business-minded features (ROI, franchises, star power, genres), run exploratory analysis, and train **Random Forest** models to predict **log revenue**. In this project, co-author Maimuna Mustafiz and I take a side-by-side look at what features mattered more than the others specifically in the **1990s vs the 2010s**.

There is no deployed app. Our pipeline lives in **Jupyter notebooks** chained with `%run`, plus a written report in `reports/`. Clone the repo, download the CSV locally (see [data/README.md](data/README.md)), install a few Python packages, and walk through the notebooks in order.

We split the work into four notebooks so the story is easy to follow: load → engineer → explore → model. If you are reading the code, you will see how we keep **filtering decisions**, **custom features** (`detect_franchise`, ROI targets), and **model evaluation on test data** in separate steps.

### What's on `main` (current code)

The project runs as **four Jupyter notebooks**. Each step builds on the last:

- **`01_data_loading_cleaning.ipynb`** — load the raw CSV, inspect missing values, filter to released films with meaningful budget/revenue
- **`02_feature_engineering.ipynb`** — `%run` notebook 01, then add `log_revenue`, `profit_ratio`, `is_success` (>2× ROI), `primary_genre`, `is_franchise`, `has_star_power`, release timing, and decade columns
- **`03_exploratory_analysis.ipynb`** — `%run` notebook 02, then charts and groupby tables on franchises, genres, star power, and budget tiers
- **`04_modeling_and_insights.ipynb`** — `%run` notebook 03, then era-split **Random Forest** models, R² / MAE, and feature-importance plots

Exported figures for the README live in `assets/figures/`. The full narrative write-up is in [`reports/Report.pdf`](reports/Report.pdf).

<p align="center">
  <img src="assets/figures/data-analysis-overview.png" alt="EDA overview — budget trends, franchise revenue, genres, success rates" width="720">
</p>

<p align="center">
  <img src="assets/figures/feature_importance_eras.png" alt="Random Forest feature importance — 1990s vs 2010s" width="720">
</p>

#### Key concepts used in this project

- **Heavy filtering with intent** — 1,072,255 rows → 7,233 films: `Released` only, `release_year >= 1990`, budget and revenue above $100k
- **Business-style target** — `is_success` when `revenue / budget > 2` (2× return on investment), not just “made money”
- **`extract_primary_genre()`** — parses `genres_list` strings with `ast.literal_eval` and takes the first genre
- **`detect_franchise()`** — regex + keyword matching on titles (Marvel, Star Wars, sequels, “Part 2”, etc.)
- **Log transforms** — `log_revenue` and `log_budget` via `np.log1p` for modeling skewed dollar amounts
- **EDA before modeling** — franchise vs non-franchise tables, genre profitability, star-power splits, budget-tier success over decades
- **Era comparison** — separate Random Forest models on 1990s (`release_year < 2000`) vs 2010s (`release_year >= 2010`) holdouts
- **One-hot encoding** — `release_season` expanded with `pd.get_dummies(drop_first=True)` inside the model prep
- **Notebook chaining** — `%run` keeps one kernel session so `df_clean` flows 01 → 02 → 03 → 04 without re-saving intermediate files
- **Feature importance** — `RandomForestRegressor.feature_importances_` compared across decades (budget vs popularity shift)

## Getting Started

### **Run it locally** (if you are cloning or re-running the analysis)

You need **Python 3** and **Jupyter**. The raw dataset is **not** in the repo — grab it from Kaggle first.

#### **Prerequisites**

- **Python 3.10+** (3.11 works fine)
- **pip** and a virtual environment (recommended)
- **Git** (only if you use `git clone` below; otherwise use GitHub **Code → Download ZIP**)
- A free [Kaggle](https://www.kaggle.com) account to download the dataset

#### Check that Git is installed (only if you clone)

```bash
git --version
```

#### **Installing**

##### 1. Clone this repository and open the project directory

```bash
git clone https://github.com/soikat27/movie-box-office-predictor.git
```

```bash
cd movie-box-office-predictor
```

##### 2. Download the dataset

Follow the steps in **[data/README.md](data/README.md)**. Short version:

1. Open the [Kaggle dataset page](https://www.kaggle.com/datasets/shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m/data)
2. Download the CSV
3. Place it in `data/` as `IMDB TMDB Movie Metadata Big Dataset (1M).csv`

##### 3. Create a virtual environment and install packages

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

#### **Running locally**

Start Jupyter from the project root (or open `notebooks/` in your IDE):

```bash
jupyter notebook
```

Open the notebooks **in order** and use **Run All** on each:

1. `notebooks/01_data_loading_cleaning.ipynb`
2. `notebooks/02_feature_engineering.ipynb`
3. `notebooks/03_exploratory_analysis.ipynb`
4. `notebooks/04_modeling_and_insights.ipynb`

> **Note:** Notebook 02+ use `%run` on the previous notebook. After a **kernel restart**, run from the top — do not jump straight to the feature-engineering cell or you will get `df_clean not defined`.

> **Path tip:** Notebook 01 loads `../data/IMDB TMDB Movie Metadata Big Dataset (1M).csv`. If you get a file-not-found error, check that the CSV is in `data/` with the exact filename from [data/README.md](data/README.md).

## Using the project

Same flow whether you cloned the repo or downloaded a ZIP.

### What each notebook does

- **01 — Cleaning** — raw shape `(1072255, 42)` → cleaned `(7233, 42)`; inspect `budget`, `revenue`, `release_date`, `status`, `genres_list`
- **02 — Features** — median budget ~$15M, median revenue ~$21M, ~44.7% of films hit the 2× ROI success bar; franchise detection on ~6.3% of titles
- **03 — EDA** — four-panel overview, franchise vs non-franchise financials, genre profitability, star-power impact, budget-tier success trends
- **04 — Modeling** — Random Forest on `log_revenue`; compare 1990s vs 2010s performance and drivers

### Key findings

- **Franchises punch above their weight** — median revenue ~$100M vs ~$19M for non-franchise; success rate ~70% vs ~43%
- **Star power helps** — films with a top-billed `Star1` show higher median revenue and success rate in the groupby tables
- **Budget still matters, but the story shifted** — in the 1990s model, **popularity** edges out **log_budget** in importance; in the 2010s, **log_budget** dominates (~60% importance)
- **Model scores (test set)** — 1990s R² **0.560**, MAE **$32.48M**; 2010s R² **0.611**, MAE **$67.43M** (box office is a hard target — and, we report these with context)

### Usage tips

- Run notebooks **01 → 04** in one order and view the quick analysis 
- Read `reports/Report.pdf` for the full analysis report

## Repo layout

```text
movie-box-office-predictor/
├── data/
│   └── README.md              # how to download the Kaggle CSV
├── notebooks/
│   ├── 01_data_loading_cleaning.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   └── 04_modeling_and_insights.ipynb
├── assets/figures/            
├── reports/
│   └── Report.pdf             # full analysis report
├── LICENSE
└── README.md
```

## Built with

- **Python 3**
- **[pandas](https://pandas.pydata.org/)** — loading, filtering, groupbys, `get_dummies`
- **[NumPy](https://numpy.org/)** — log transforms, numeric ops
- **[Matplotlib](https://matplotlib.org/)** & **[seaborn](https://seaborn.pydata.org/)** — EDA plots
- **[scikit-learn](https://scikit-learn.org/)** — `RandomForestRegressor`, `train_test_split`, `r2_score`, `mean_absolute_error`
- **Jupyter Notebook** — analysis and presentation
- **`re`** & **`ast`** (stdlib) — franchise title patterns and safe genre parsing
- **[Kaggle — IMDB and TMDB Movie Metadata Big Dataset (1M)](https://www.kaggle.com/datasets/shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m/data)** — source data

## Contributing

If you spot a bug in the cleaning logic, a clearer plot label, or a better way to detect franchises — open an issue or send a PR.

## Authors

- **Soikat Saha**
- **Maimuna Mustafiz**

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

The **IMDB/TMDB dataset** is third-party data from Kaggle. We do not own it; see the dataset page for its terms and attribution.

## Acknowledgments

- **[shubhamchandra235 on Kaggle](https://www.kaggle.com/datasets/shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m/data)** — for publishing the metadata dataset we built on
- **Professor Eatai Roth** — for guidance and feedback during early development of the analysis
- **pandas / scikit-learn docs** — `get_dummies`, `RandomForestRegressor`, and more groupbys than we'd like to admit
