# Weather Forecasting in Tampa International Airport (TPA)
This project aims to create an ml-backed weather app that provides users predictions for a day's high and low temperatures from machine learning models. Everyday, an ETL pipeline will serve machine learning models weather data from the past 6 days and log both the inputs and the models' predicted daily high and low temperatures in a PostgreSQL database on Supabase. A frontend based in FastAPI will then display to users' the models' predictions for a given day.

## Project Overview
### Goal
The project's development is split into three main stages:
- **Exploratory Data Analysis & Model Training:** Analyze bulk historical weather data from Tampa International Airport (TPA) to identify important features for predicting daily high and low temperatures. The data will then be used to train a series of baseline and ml models for daily high and low temperature prediction
- **Data Engineering:** Create an ETL pipeline that collects recent temperature data from TPA and uses the previously defined models to create predictions for the current day's daily high and low temperatures. The etl pipeline script will run daily, logging both predictions and input data being stored in a PostgreSQL databases.
- **Web Development:** Create and deploy a web application that enables users to view daily temperature predictions made throughout 2027.

This project came out of a desire to practice "going beyond the jupyter notebook". I wanted to actually use the models I have trained in a deployed setting in addition to touch on skills related to Data Engineering (with ETL) and Software Engineering (with web development).

Currently, I have wrapped up model training and the recurring ETL pipeline. I will now begin work on a FastAPI application that enables users to scroll through model predictions.

### Data Sources
This project makes use of two main data sources:
1. `data/raw/GHCND_1980_to_2026.csv`: A csv file collected from NOAA's GHCNd database. Contains daily weather data from TPA from 1/1/1980-10/18/2026. Only the data from 1980-2025 was used during model training.
2. [NOAA's weather.gov API](https://api.weather.gov/): A REST API offered by NOAA that provides realtime access to recent weather readings at TPA.

### File Structure

```text
WeatherPrediction/
├── README.md
├── artifacts/                          # Latest production models and final training metrics
├── data/
│   ├── api_exploration/                # Contains sample API data back when I sampled various APIs
│   └── raw/                            # Contains GHCND data used in training
├── notebooks/
│   ├── data_analysis.ipynb             # Exploratory data analysis of GHCND
│   ├── figures/
│   │   ├── baseline_plots/             # Contains plots showcasing % improvement from baselines
│   │   ├── metric_plots/               # Contains barplots for RMSE, MAE, and ME metrics
│   │   ├── prediction_plots/           # Contains time series plots of model performance
│   │   └── tree_plots/                 # Contains plots summarizing XGBoost model's performance
│   ├── model_baseline_training.ipynb   # Performs an analysis of different baselines and ml models
│   └── utils.py                        # Utilities for model_baseline_training.ipynb
├── pyproject.toml
├── requirements.txt
├── src
│   └── weather_forecasting/
│       ├── __init__.py
│       ├── db/
│       │   ├── __init__.py
│       │   ├── database_models.py      # SQLAlchemy database schemas
│       │   ├── init_db.py              # Contains code for database CLI commands
│       │   └── session.py              # Defines LocalSession object
│       ├── etl/
│       │   ├── __init__.py
│       │   ├── model_wrappers.py       # Defines classes used to run AI models with ETL data
│       │   └── pipeline.py             # Defines code for etl pipeline
│       └── model_training/
│           ├── __init__.py
│           └── train_models.py         # Trains models for predictions using entire 1980-2025 data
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

## ETL

The ETL pipeline is defined within `src/weather_forecasting/etl/pipeline.py` and operated in a Github Actions cron job. Everyday, an etl workflow gathers daily high and low temperature values from the last 6 days via the `weather.gov` API and serves those inputs into machine learning models. 

Data gathered is logged into a PostgreSQL database hosted on Supabase, with input data being logged into a `noaa_inputs` table, model predictions being logged into a `model_predictions` table, and the tmax/tmin values for previous days being stored within a `actual_weather` table.

NOAA's weather.gov API does not directly output daily aggregate measurements; it instead provides a series of single timepoint weather measurements. Gathering daily high and low temperature data for the past 6 days means aggregating these individual datapoints into max and min values. One point of concern I notice stems from the importance of datapoint spread, as points clustered in the daytime will miss the lows of nightime, and points clustered in the nighttime will miss the highs of daytime. Thus, as a data quality check, I will also log the amount of points found throughout the day (6:00 AM EST to 6:00 PM EST) and night (12:00 AM EST to 6:00 AM EST and 6:00 PM EST to 12:00 AM EST). If no points are found during a day, TMAX is defaulted to -9999, TMIN is defaulted to 9999, day_count is defaulted to 0, and night_count is defaulted to 0.

Further tweaks to the ETL pipeline will be made overtime as I see how the API works over long stretches of time. I am specifically keen on understanding how the API operates (or fails) when TPA's weather station is down before adding more data quality checks.

## Backend
- This section is work in progress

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

This repository was made with PostgreSQL in mind; other versions of SQL might work, but there is no guarantee. For local hosting, `.env` file must be made to hold the database url in a `DATABASE_URL` environment variable.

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

Without uv, running `run_pipeline` alone should work as long as you setup and enter the right python venv.

Running the pipeline will collect and process predictions for the current day. If a table has already logged predictions or inputs for the current day, data will not be replaced until it is manually deleted.

It is recommended that you start the etl command sometime after 6:00 AM EST. This is because NOAA's weather API is sometimes 5-6 hours behind the current time.
