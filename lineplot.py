import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import numpy as np


sns.set_theme(style="whitegrid")
warnings.simplefilter(action='ignore', category=FutureWarning)

file_name = 'datasets/listings.csv'

try:
    print("setting dtype for host_since to str")
    df = pd.read_csv(file_name, dtype={'host_since': str})

    print("Converting 'host_since' to datetime")
    df['host_since'] = pd.to_datetime(df['host_since'], format='%d/%m/%y', errors='coerce')

    print("Data loaded and 'host_since' column converted.")

    if 'price' in df.columns and df['price'].dtype == 'object':
        print("Converting 'price' column to numeric")
        df['price'] = df['price'].replace({r'\$': '', ',': ''}, regex=True).astype(float)

    if 'host_response_rate' in df.columns and df['host_response_rate'].dtype == 'object':
        print("Converting 'host_response_rate' column to numeric")
        df['host_response_rate'] = df['host_response_rate'].str.replace('%', '', regex=False).astype(float) / 100.0

    print("Calculating price to 'daily_price'")
    if 'price' in df.columns and 'minimum_nights' in df.columns:
        df['daily_price'] = df['price'] / df['minimum_nights']
        df['daily_price'].replace([np.inf, -np.inf], np.nan, inplace=True)
        print("'daily_price' column created.")
    else:
        print("Warning: 'price' or 'minimum_nights' column not found. Skipping 'daily_price' calculation.")
        df['daily_price'] = df.get('price')

    print("Data ready for plotting.")


    print("Preparing data for time-series plots...")
    df_time = df.dropna(subset=['host_since', 'daily_price'])

    df_time = df_time.set_index('host_since')

    if df_time.empty:
        print("Warning: No valid time-series data found after removing missing dates/prices.")
    else:
        print("Generating plot 9: Growth of New Hosts Over Time")

        host_growth = df_time.resample('M').size()

        plt.figure(figsize=(12, 7))
        sns.lineplot(data=host_growth)
        plt.title('Growth of New Hosts Over Time (Monthly)')
        plt.xlabel('Year')
        plt.ylabel('Number of New Hosts')
        plt.savefig('plot_9_host_growth_monthly.png')
        plt.clf()
        print("Plot 9 saved successfully.")

        print("Generating plot 10: Average Daily Price of New Listings Over Time")

        price_trend = df_time['daily_price'].resample('M').mean()

        price_trend_smooth = price_trend.rolling(12).mean()

        plt.figure(figsize=(12, 7))
        sns.lineplot(data=price_trend, label='Monthly Average', alpha=0.5)
        sns.lineplot(data=price_trend_smooth, label='12-Month Moving Average', color='red', linewidth=2.5)

        plt.title('Average Daily Price of New Listings Over Time')
        plt.xlabel('Year')
        plt.ylabel('Average Daily Price')
        plt.legend()
        plt.ylim(0, 850)
        plt.savefig('plot_10_avg_price_trend.png')
        plt.clf()
        print("Plot 10 saved successfully.")


    print("\nAll line plots have been saved as PNG files in directory!")

except FileNotFoundError:
    print(f"Error: The file '{file_name}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")