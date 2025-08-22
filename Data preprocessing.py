# Import necessary libraries
import pandas as pd
import numpy as np
from pyod.models.iforest import IForest
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Set plotting style
sns.set(style="whitegrid")

# Load the dataset
try:
    df = pd.read_csv('wind_and_weather_data.csv', index_col='timestamp', parse_dates=True)
except FileNotFoundError:
    print("Error: 'wind_and_weather_data.csv' not found.")
    print("Please make sure you have run the data acquisition script from Part 1 first.")
    # As a fallback for demonstration, create a dummy dataframe
    dates = pd.to_datetime(pd.date_range(start='2023-01-01', periods=100, freq='H'))
    data = {
        'total_wind_generation': np.random.rand(100) * 1000,
        'wind_speed_10m': np.random.rand(100) * 15,
        'wind_direction_10m': np.random.randint(0, 360, 100)
    }
    df = pd.DataFrame(data, index=dates)
    df.index.name = 'timestamp'


print("Data loaded successfully. Here's a preview:")
print(df.head())
print("\nData Info:")
df.info()

# Check for missing values
print(f"\nMissing values before cleaning:\n{df.isnull().sum()}")

# Forward fill missing values
df.ffill(inplace=True)

print(f"\nMissing values after cleaning:\n{df.isnull().sum()}")

# Initialize the Isolation Forest model
# Contamination is the expected proportion of outliers in the data
clf = IForest(contamination=0.01, random_state=42)

# We'll focus on detecting outliers in our target variable
target_variable = 'total_wind_generation'
values = df[target_variable].values.reshape(-1, 1)

# Fit the model and predict outliers
# 1 means outlier, 0 means inlier
df['outlier'] = clf.fit_predict(values)

print(f"\nNumber of outliers detected: {df['outlier'].sum()}")

# Visualize the outliers
plt.figure(figsize=(15, 6))
plt.plot(df.index, df[target_variable], label='Total Wind Generation')
plt.scatter(df[df['outlier'] == 1].index,
            df[df['outlier'] == 1][target_variable],
            color='red', label='Outlier')
plt.title('Outlier Detection using Isolation Forest')
plt.xlabel('Timestamp')
plt.ylabel('Wind Generation (MWh)')
plt.legend()
plt.show()

# Replace outliers with a 24-hour rolling median
rolling_median = df[target_variable].rolling(window=24, center=True, min_periods=1).median()
df.loc[df['outlier'] == 1, target_variable] = rolling_median[df['outlier'] == 1]

# Drop the outlier column as it's no longer needed
df.drop('outlier', axis=1, inplace=True)

print("\n Outliers have been handled by replacing them with the rolling median.")

# Create time-based features
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month

# Create a lag feature (generation from 1 hour ago)
df['generation_lag_1h'] = df[target_variable].shift(1)

# Create a rolling mean feature (average generation over the last 24 hours)
df['generation_rolling_mean_24h'] = df[target_variable].rolling(window=24).mean()

# Since the lag and rolling features create NaNs at the beginning, we'll backfill them
df.bfill(inplace=True)

print("\nNew features created. Here's a preview of the data with new features:")
print(df.head())

# Initialize the scaler
scaler = MinMaxScaler()

# Scale the data
scaled_data = scaler.fit_transform(df)

# Create a new dataframe with the scaled data
df_scaled = pd.DataFrame(scaled_data, index=df.index, columns=df.columns)

print("\nData has been scaled. Here's a preview of the scaled data:")
print(df_scaled.head())

# Save the processed data
df_scaled.to_csv('processed_wind_and_weather_data.csv')

print("\nProcessed data saved to 'processed_wind_and_weather_data.csv'.")
print("We are now ready for model development!")



