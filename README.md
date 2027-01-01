# Weather Forecasting for Tampa International Airport (TPA)
![Image of Application](img/website_photo.png)

An end-to-end ML project focused on training and deploying baseline and ml models for predicting daily high and low temperatures. 

There are three parts: 
- An EDA Analysis to define a level of expectation for future model performance in deployment
- A daily running ETL Github Actions Workflow that loads daily predictions into a PostgreSQL database on Supabase
- A FastAPI backend defining endpoints and a frontend for showing model predictions

## Project Overview

### Data Sources
This project makes use of two main data sources:
1. `data/raw/GHCND_1980_to_2026.csv`: A csv file collected from NOAA's GHCNd database. Contains daily weather data from TPA from 1/1/1980-10/18/2026. Only the data from 1980-2025 was used during model training.
2. [NOAA's weather.gov API](https://api.weather.gov/): A REST API offered by NOAA that provides realtime access to recent weather readings at TPA.

### Application Architecture

![Application Architecture](img/system_diagram.svg)

### File Structure

```text
WeatherPrediction/
├── artifacts/                              # Latest production models and final training metrics
├── data/ 
│   ├── api_exploration/                    # Sample API data back when I sampled various APIs
│   └── raw/                                # GHCND data used in training
├── frontend/
│   ├── static/                             # Static css and svg files used for the frontend
│   └── templates/                          # Jinja HTML Templates
├── notebooks/
│   ├── data_analysis.ipynb                 # EDA of initial GHCND data
│   ├── figures/
│   │   ├── baseline_plots/                 # Plots showcasing % improvement from baselines
│   │   ├── metric_plots/                   # Barplots for RMSE, MAE, and ME metrics
│   │   ├── prediction_plots/               # Time series plots of model performance
│   │   └── tree_plots/                     # Plots summarizing XGBoost model's performance
│   ├── model_baseline_training.ipynb       # Train/val/test analysis of model
│   └── utils.py
├── src
│   └── weather_forecasting/
│       ├── __init__.py
│       ├── app/                            # Defines endpoints and schemas for fastapi backend
│       │   ├── __init__.py
│       │   ├── app.py
│       │   ├── dependencies.py
│       │   ├── main.py
│       │   ├── routers/
│       │   └── schemas.py
│       ├── db/                             # Defines database schema a session factories
│       │   ├── __init__.py
│       │   ├── async_session.py
│       │   ├── database_models.py
│       │   ├── init_db.py
│       │   └── session.py
│       ├── etl/                            # Defines etl pipeline code (run daily via GitHub Actions)
│       │   ├── __init__.py
│       │   ├── model_wrappers.py
│       │   └── pipeline.py
│       └── model_training/                 # Defines code for training models
│           ├── __init__.py
│           └── train_models.py
├── README.md
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## EDA / Model Training Methodology

### Data Analysis / Feature Engineering
My EDA of `GHCND_1980_to_2026.csv` revealed two important patterns:
- A strong correlation between the daily high (TMAX) and low (TMIN) temperatures of previous days with the daily high and low temperatures the current day.
- A strong temporal relationship in the daily high and low temperatures as the year shifts between Spring, Summer, Fall, and Winter seasons.

To capture these insights within features for my ml models, I created lag features from TMAX/TMIN values spanning the last 6 days and generated fourier features over a period of 365 days for the current and last 6 days. The 6 day limit matches the maximum span of NOAA'a API, which is the previous 6 days.

### Models / Baselines Evaluated
In `model_baseline_training.ipynb`, I evaluated 2 baseline models and 3 machine learning models across a train, validation, and test set split.

#### Baseline Models
- **Climatological:** Predicts a day's high and low temperatures based on the average high and low temperatures seen on that day of the year across the training set
- **Persistence:** Predicts a day's high and low temperatures based on the high and low temperatures of the previous days

#### Machine Learning Models
- **Linear Regression:** Finds the linear relationship between a day's high and low temperatures with the day's current fourier feature value, the high and low temperatures of the last 6 days, and fourier features of the last 6 days
- **XGBoost Regressor:** Uses an ensemble of decision trees to model nonlinear relationships between current day fourier features, lagged-fourier features, and lagged-temperature features and the day's high and low temperatures.
- **LSTM:** Uses an LSTM layer to learn patterns in daily high and low temperatures and fourier features over the last 6 days. The final LSTM layer's hidden output is then concatenated with the current day's fourier features to serve as inputs to a dense neural network that predicts the day's high and low temperatures

### Train / Validation / Test Split

| Split | Years |
|---|---|
| Training | 1980-2010 |
| Validation | 2011-2017 |
| Test | 2018-2025 |

### Key Results

This project measured model performance in terms of MAE (to get the average temperature deviation), ME (to detect tendencies to under- or over-predict temperatures), and RMSE (to give a measure of model fit in models trained via MSE). I also analyzed the percent at which the ml models' MAE scored improved upon the persitence and climatological baselines' MAE scores.

Each ML model substantially improved upon the climatological baseline across each metric in both high and low temperature prediction. This is likely due to the climatological model failing to account for higher temperatures appearing after the training set period while the models' (able to take in TMAX/TMIN lag features) were more resistant to that shift. Improvements upon the persistence baseline were more modest, highlighting the predictive power of previous day temperatures on next day temperatures.

Based on this analysis, LSTM is the best performing model in terms of MAE, RMSE, and the magnitude of ME in the test set. However, LSTM only slightly performs better than the linear model and xgboost model, with all ml models also only slightly outperforming persistence. As a hypothesis, persistence is likely to cause errors during periods of extreme temperature shift (like sudden cold fronts). Further improvements would involve improving models' ability to make accurate predictions even within such shifts.

Below are some plots highlighting the most important results of model training. More figures can be found in the `notebook/figures/`. (As a side note, the training set for the persistence baseline, climatological baseline, and the machine learning models do slightly differ in size given that persistence needs a 1 day lag feature, climatological needs no lag feature, and ml models need 6 day lag features, so I interpret train metrics as general measures of model fit; validation and testing set however are exactly the same in size for every model and baseline.)

#### MAE Across Models & Baselines
![MAE metric plot](notebooks/figures/metric_plots/model_MAE_comparison.png)

#### ME Across Models & Baselines
![ME metric plot](notebooks/figures/metric_plots/model_ME_comparison.png)

#### RMSE Across Models & Baselines
![RMSE metric plot](notebooks/figures/metric_plots/model_RMSE_comparison.png)

#### Percent Improvement Against Climatological's MAE

![Climatological Baseline Plot](notebooks/figures/baseline_plots/baseline_skill_climatological.png)

#### Percent Improvement Against Persistence's MAE

![Persistence Baseline Plot](notebooks/figures/baseline_plots/baseline_skill_persistence.png)

#### Performance over 2025

![2025 Performance](notebooks/figures/prediction_plots/test_2025_model_predictions.png)

## Setup / Scripts
### Setting Up Local Environment
This project requires Python 3.14 or later. The recommend setup uses `uv`:
```
uv sync
```

Alternatively, you may create a venv and install used packages from `requirements.txt`:
```
python -m venv .venv
./.venv/Scripts/activate
python -m pip install -r requirements.txt
```

This repository was made with PostgreSQL in mind; other versions of SQL might work, but there is no guarantee.

For local hosting, `.env` file must be made based on the provided `.env.example`.

### Reproducing Production Training Results
This repository offers a python-based cli command for retraining production models. This won't be used during deployment, but is provided for replicability

On `uv`, run:
```
uv run training
```
Alternatively, on standard Python, run while in your venv:
```
training
```

### Running the Notebooks
To review work done during EDA and model training, you may open a jupyter lab instance.

On `uv`, run:
```
uv run jupyter lab
```

Alternatively, on standard Python, run while in your venv:
```
jupyter lab
```

Then open any of the notebooks provided in `notebooks/`.

### Database Operations
Creating and clearing database tables is handled via two cli commands defined in `pyproject.toml`.

To create tables on uv, run:
```
uv run init_db
```

To clear tables on, run:
```
uv run reset_db
```

Without uv, running `init_db` or `reset_db` alone should work as long as you setup and enter the right python venv.

### Running ETL
To start the etl pipeline script for today, run:
```
uv run run_pipeline
```

Without uv, run within an appropriate venv:
```
run_pipeline
```

Running the pipeline will collect and process predictions for the current day. If a table has already logged predictions or inputs for the current day, data will not be replaced until it is manually deleted.

It is recommended that you start the etl command sometime after 6:00 AM EST. This is because NOAA's weather API is sometimes 5-6 hours behind the current time.

### Running Backend
To start the FastAPI Backend, run:
```
uv run init_backend
```

Without uv, run within an appropriate venv:
```
init_backend
```

With the backend running on a console, the console should provide you the appropriate link (typically http://localhost:8000 works).

http://localhost:8000 reroutes to a frontend displaying the latest predictions; for more information on other endpoints, lookup http://localhost:8000/docs.