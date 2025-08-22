import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
from dl_hourly_data import df_energy

# Set plotting style
sns.set(style="whitegrid")
# Setup the Open-Meteo API client with cache and retry
cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# Define locations and parameters
locations = {
    "onshore_central": {"latitude": 51.31, "longitude": 9.50},
    "offshore_northsea": {"latitude": 54.5, "longitude": 7.0}
}
url = "https://archive-api.open-meteo.com/v1/archive"

# Define the date range (must match energy data)
start_date = "2020-01-01"
end_date = "2023-12-31"

weather_data = {}

for name, coords in locations.items():
    params = {
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["wind_speed_100m", "wind_direction_100m"]
    }

    print(f"Fetching weather data for {name}...")
    responses = openmeteo.weather_api(url, params=params)
    response = responses

    # Process hourly data
    hourly = response.Hourly()
    hourly_wind_speed_100m = hourly.Variables(0).ValuesAsNumpy()
    hourly_wind_direction_100m = hourly.Variables(1).ValuesAsNumpy()

    hourly_data = {
        "date": pd.to_datetime(hourly.Time(), unit="s", utc=True),
        f"wind_speed_100m_{name}": hourly_wind_speed_100m,
        f"wind_direction_100m_{name}": hourly_wind_direction_100m
    }

    hourly_df = pd.DataFrame(data=hourly_data)
    hourly_df.set_index("date", inplace=True)
    weather_data[name] = hourly_df

# Combine weather data into a single DataFrame
df_weather = pd.concat(weather_data.values(), axis=1)

# Resample to hourly frequency and forward fill to handle any minor gaps
df_weather = df_weather.resample('h').mean().ffill()

print("Weather data download complete.")
print(df_weather.head())

# Merge with energy data
# Ensure the timezone of the energy data index is also UTC for a clean merge
if 'df_energy' in locals():
    df_energy.index = df_energy.index.tz_localize('Europe/Berlin').tz_convert('UTC')
    df_final = pd.merge(df_energy, df_weather, left_index=True, right_index=True, how='inner')
    print("Final merged DataFrame:")
    print(df_final.head())
else:
    print("Energy data not available for merging.")