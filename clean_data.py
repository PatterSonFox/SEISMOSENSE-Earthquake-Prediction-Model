import pandas as pd

# Load original data
df = pd.read_csv('Earthquakes_South_Asia.csv')

# Selecting relevant features
features = ['latitude', 'longitude', 'depth', 'depthError', 'magError']
target = 'mag'

# Creating clean dataframe by dropping rows with nulls in these specific columns
df_clean = df[features + [target]].dropna()

# Save the cleaned data
df_clean.to_csv('cleaned_earthquake_data.csv', index=False)
print(f"Cleaned data saved! Total rows: {len(df_clean)}")