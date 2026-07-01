# Data

The raw dataset is **not** included in this repo — the file is too large for GitHub.

## Dataset

**IMDB and TMDB Movie Metadata Big Dataset (1M)**  
~1 million movies, 42 columns (budget, revenue, genres, cast, release date, etc.)

**Source:** [Kaggle — IMDB and TMDB Movie Metadata Big Dataset (1M)](https://www.kaggle.com/datasets/shubhamchandra235/imdb-and-tmdb-movie-metadata-big-dataset-1m/data)


## How to download

1. Create a free [Kaggle](https://www.kaggle.com) account if you don't have one.
2. Open the dataset link above and click **Download**.
3. Unzip the file if Kaggle gives you a `.zip` archive.
4. Move the CSV into this folder (`data/`).

The filename should be:

```
IMDB TMDB Movie Metadata Big Dataset (1M).csv
```

Your folder should look like this:

```
movie-box-office-predictor/
└── data/
    └── IMDB TMDB Movie Metadata Big Dataset (1M).csv
```


## Running the notebooks

Once the file is in place, open the notebooks in order (`01` → `02` → `03` → `04`) from the `notebooks/` folder. Notebook `01` loads the CSV from `../data/`.

If you get a file-not-found error, double-check:
- the CSV is inside `data/` (not the repo root)
- the filename matches exactly (including spaces and capitalization)


## What happens to the data in this project

The notebooks filter the raw file down to **~7,200 released films** from 1990 onward with valid budget and revenue. That cleaned dataset stays in memory as you run through the pipeline — you don't need to download anything else.
