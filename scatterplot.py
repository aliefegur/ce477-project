import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import geopandas as gpd
import contextily as ctx
import numpy as np

sns.set_theme(style="whitegrid")

warnings.simplefilter(action='ignore', category=FutureWarning)

file_name = 'datasets/listings.csv'

try:
    print("setting dtype for host_since to str")
    df = pd.read_csv(file_name, dtype={'host_since': str})

    print("Converting 'host_since' to datetime")
    df['host_since'] = pd.to_datetime(df['host_since'], format='%Y-%m-%d', errors='coerce')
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


    print("Generating plot 1: Geographical Distribution")
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df.longitude, df.latitude),
        crs="EPSG:4326"
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    gdf.plot(
        ax=ax,
        column='neighbourhood_group_cleansed',
        legend=True,
        markersize=10,
        alpha=0.6,
        legend_kwds={'title': "Neighborhood Group"}
    )
    ctx.add_basemap(
        ax,
        crs=gdf.crs.to_string(),
        source=ctx.providers.OpenStreetMap.Mapnik,
        alpha=0.7
    )
    ax.set_title('Geographical Distribution of Listings by Neighborhood')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    plt.savefig('plot_1_geo_distribution.png')
    plt.clf()
    print("Plot 1 saved successfully.")

    print("Generating plot 2: Daily Price vs. Accommodates")
    plt.figure(figsize=(12, 7))

    sns.scatterplot(
        data=df,
        x='accommodates',
        y='daily_price',
    )

    plt.title('Daily Price vs. Number of People Accommodated')
    plt.xlabel('Accommodates')
    plt.ylabel('Daily Price')


    plt.ylim(0, 24000)

    plt.savefig('plot_2_daily_price_vs_accommodates_scatter.png')
    plt.clf()

    print("Generating plot 3: Daily Price vs. Review Score")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='review_scores_rating', y='daily_price')
    plt.title('Daily Price vs. Review Score Rating')
    plt.xlabel('Review Score Rating (1-5)')
    plt.ylabel('Daily Price')
    plt.ylim(0, 24000)
    plt.savefig('plot_3_daily_price_vs_review_score.png')
    plt.clf()


    print("Generating plot 4: Review Score vs. Number of Reviews")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='number_of_reviews', y='review_scores_rating')
    plt.title('Review Score vs. Number of Reviews')
    plt.xlabel('Number of Reviews')
    plt.ylabel('Review Score Rating')
    plt.savefig('plot_4_review_score_vs_count.png')
    plt.clf()

    print("\nAll plots have been saved as PNG files in directory!")

except FileNotFoundError:
    print(f"Error: The file '{file_name}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")
