# What Makes a Movie Successful?

Predicts a film's chances of success **before release** from TMDB 5000 metadata, with two CatBoost classifiers and a local web app.

| Model | Target | Test ROC-AUC (2013–2016 films) |
|---|---|---|
| Commercial success | worldwide revenue > 2 × budget | 0.69 |
| Audience success | TMDB rating ≥ 7.0 (films with ≥ 100 votes) | 0.78 |

The models are trained on films released up to 2012 and evaluated once on 2013–2016 releases. They use only information known before release; revenue, ratings, vote counts and popularity are never used as features. "Revenue > 2 × budget" is a **proxy** for commercial success, not profit. See [model_report.md](model_report.md) for the full evaluation, leakage checks and limitations.

## Folder structure

```
.
├── main.py                    Web app server (Python standard library + CatBoost)
├── web/
│   ├── index.html             The whole front end (HTML, CSS and JS in one file)
│   └── assets/                Optional background image (see "Background image" below)
├── data/
│   ├── tmdb_5000_movies.csv   Original TMDB data (never modified)
│   ├── tmdb_5000_credits.csv  Original TMDB data (never modified)
│   └── processed/             Cleaned data written by data_cleaning.py
│       ├── movies_merged_clean.csv   Used by EDA, training and the app
│       ├── movies_clean.csv
│       └── credits_clean.csv
├── models/
│   ├── {commercial,audience}_catboost.cbm          Evaluated models, used by the app
│   ├── {commercial,audience}_catboost_deploy.cbm   Same settings, refit on all eligible films
│   └── {commercial,audience}_meta.json             Features, decision threshold, test metrics
├── outputs/
│   ├── *.png, eda_stats.json  EDA charts and statistics
│   └── ml/                    Predictions, feature importance, metrics, evaluation charts
├── data_cleaning.py           Step 1: clean the raw CSVs
├── eda.py                     Step 2: exploratory analysis
├── train_catboost.py          Step 3: train and evaluate both models
├── data_cleaning_report.md    What was cleaned and why
├── eda_report.md              EDA findings
├── model_report.md            Model results, leakage checks, limitations
└── requirements.txt           Pinned direct dependencies
```

## Setup

The project needs **Python 3.14**: the pinned CatBoost 1.2.10 wheel is built for 3.14 (`cp314`).

```powershell
py -3.14 -m venv .venv314
.venv314\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins the four packages the code imports: catboost, matplotlib, numpy and pandas. pip installs their own dependencies automatically. scikit-learn, PyTorch and TabPFN are **not** needed; all metrics are computed with NumPy.

## Run the web app

```powershell
.venv314\Scripts\python.exe main.py
```

Then open **http://127.0.0.1:8000**. To use another port, add `--port 8765`.

- Fill in the form, or press **Fill example** for a random realistic film, then press **Predict**.
- Each result shows a verdict, the model score against its decision threshold, a percentile rank among 2013–2016 test films, and the factors that pushed the prediction up or down.
- The score ranks films; it is **not** a calibrated probability.
- Changes to `web/index.html` appear on a page refresh. Changes to `main.py` need a server restart.

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/meta` | Form options (genres, languages, known people and companies), thresholds, test metrics |
| POST | `/api/predict` | JSON film details → both predictions with explanations |
| GET | `/assets/<file>` | Image files from `web/assets/` only (jpg, png, webp, gif, avif) |

### Background image (optional)

Put an image at `web/assets/doomsday-bg.gif`, `.webp` or `.jpg`. The page uses the first of these that exists, dimmed behind a dark overlay. Without one, it shows a gradient background. If the system asks for reduced motion, an animated image is shown as a still frame. Use an image you have the rights to use.

## Rebuild everything from the raw data

Run from the project folder, in this order:

```powershell
.venv314\Scripts\python.exe data_cleaning.py    # -> data/processed/, data_cleaning_report.md
.venv314\Scripts\python.exe eda.py              # -> outputs/*.png, eda_report.md (written separately)
.venv314\Scripts\python.exe train_catboost.py   # -> models/, outputs/ml/, model_report.md (about 5 minutes)
```

Training uses fixed random seeds, so a re-run reproduces the same models and metrics. The raw CSVs in `data/` are only read, never modified.

## Notes

- On machines with Windows Application Control, importing scikit-learn can be blocked by DLL policy. The project does not use it, so this does not matter.
- Data: [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata), a 2017 snapshot.
