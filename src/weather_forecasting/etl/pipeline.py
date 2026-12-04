"""
Stages:
- Extract
    - Take data from NOAA API

- Transform
    - Convert NOAA API into a readable pandas dataframe

- Transform
    - Provide Dataframe to each model to retrieve predictions

- Load
    - Load Input Data and Model Predictions into A SQL database

"""

# Extract Weather
def extract_weather():
    # Pull from API


    # Convert to Pandas DataFrame
    

    # Load Data into Supabase if not present


    # Return dataframe
    pass

# Create & Load Outputs
def persistence_inference(api_df):
    # Run through wrapper

    # Load data to supabase if not present

    # Return Predictions for Logging
    return

def climatological_inference(api_df):
    pass
    return

def linear_inference(api_df):
    pass

    return

def xgboost_inference(api_df):
    pass

    return

def lstm_inference(api_d):
    pass

    return

def conduct_pipeline(api_df):
    api_df = extract_weather()

    return