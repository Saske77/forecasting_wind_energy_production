import pandas as pd
from deutschland import smard
from deutschland.smard.api import default_api
from datetime import datetime

# Configuration for the SMARD API client
configuration = smard.Configuration(
    host="https://www.smard.de/app"
)

# Define parameters for the data request
FILTER_ID_WIND_ONSHORE = 1001223
FILTER_ID_WIND_OFFSHORE = 1225
REGION = "DE"
RESOLUTION = "hour"

# Define the time period for data download (e.g., 2020-01-01 to 2023-12-31)
# SMARD API timestamps are in milliseconds since the epoch
start_timestamp = int(datetime(2020, 1, 1).timestamp() * 1000)
end_timestamp = int(datetime(2023, 12, 31, 23, 59, 59).timestamp() * 1000)


def download_smard_data(filter_id, region, resolution, start_ts, end_ts):
    """
    Downloads time series data from the SMARD API for a given filter and time range.
    """
    with smard.ApiClient(configuration) as api_client:
        api_instance = default_api.DefaultApi(api_client)
        try:
            # The API endpoint for time series data
            api_response = api_instance.filter_region_index_resolution_json_get(
                filter=int(filter_id),
                region=region,
                resolution=resolution,
                from_timestamp=start_ts,
                to_timestamp=end_ts
            )

            # Process the response
            timestamps = [item for item in api_response.series]
            values = [item for item in api_response.series]

            # Create a pandas DataFrame
            df = pd.DataFrame({'timestamp_ms': timestamps, 'value_mwh': values})
            df['timestamp'] = pd.to_datetime(df['timestamp_ms'], unit='ms')
            df = df.set_index('timestamp').drop(columns=['timestamp_ms'])

            # Handle potential nulls or non-numeric values
            df['value_mwh'] = pd.to_numeric(df['value_mwh'], errors='coerce')

            return df

        except smard.ApiException as e:
            print(f"Exception when calling SMARD API: {e}\n")
            return None


# Download data for both onshore and offshore wind
print("Downloading Onshore Wind Generation Data...")
df_onshore = download_smard_data(FILTER_ID_WIND_ONSHORE, REGION, RESOLUTION, start_timestamp, end_timestamp)
print("Downloading Offshore Wind Generation Data...")
df_offshore = download_smard_data(FILTER_ID_WIND_OFFSHORE, REGION, RESOLUTION, start_timestamp, end_timestamp)

# Combine into a single DataFrame
if df_onshore is not None and df_offshore is not None:
    df_onshore.rename(columns={'value_mwh': 'generation_onshore_mwh'}, inplace=True)
    df_offshore.rename(columns={'value_mwh': 'generation_offshore_mwh'}, inplace=True)

    df_energy = pd.concat([df_onshore, df_offshore], axis=1)
    df_energy['generation_total_mwh'] = df_energy['generation_onshore_mwh'] + df_energy['generation_offshore_mwh']

    print("Energy data download complete.")
    print(df_energy.head())
    print(df_energy.info())
else:
    print("Failed to download one or more energy datasets.")