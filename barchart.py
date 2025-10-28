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

    print("Generating plot 5: Count of Listings by Room Type")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.countplot(
        data=df,
        x='room_type',
        order=df['room_type'].value_counts().index,
        ax=ax
    )
    ax.set_title('Number of Listings by Room Type')
    ax.set_xlabel('Room Type')
    ax.set_ylabel('Number of Listings (Count)')

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            text=f'{int(height)}',
            xy=(p.get_x() + p.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha='center', va='bottom'
        )

    plt.savefig('plot_5_room_type_count.png')
    plt.clf()
    print("Plot 5 saved successfully.")

    print("Generating plot 6: Average Daily Price by Room Type")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x='room_type', y='daily_price', ax=ax)
    ax.set_title('Average Daily Price by Room Type')
    ax.set_xlabel('Room Type')
    ax.set_ylabel('Average Daily Price')
    ax.set_ylim(0, 1250)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            text=f'{height:.2f}',
            xy=(p.get_x() + p.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha='center', va='bottom'
        )

    plt.savefig('plot_6_avg_price_by_room_type.png')
    plt.clf()
    print("Plot 6 saved successfully.")

    print("Generating plot 7: Average Rating by Superhost Status")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=df, x='host_is_superhost', y='review_scores_rating', ax=ax)
    ax.set_title('Average Rating: Superhost vs. Non-Superhost')
    ax.set_xlabel('Is Superhost?')
    ax.set_ylabel('Average Review Score Rating (1-5)')
    ax.set_ylim(4.0, 5.0)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            text=f'{height:.2f}',
            xy=(p.get_x() + p.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha='center', va='bottom'
        )

    plt.savefig('plot_7_avg_rating_by_superhost.png')
    plt.clf()
    print("Plot 7 saved successfully.")

    print("Generating plot 8: Average Daily Price by Neighborhood Group")
    fig, ax = plt.subplots(figsize=(12, 7))
    price_order = df.groupby('neighbourhood_group_cleansed')['daily_price'].mean().sort_values(ascending=False).index
    sns.barplot(
        data=df,
        x='neighbourhood_group_cleansed',
        y='daily_price',
        order=price_order,
        ax=ax
    )
    ax.set_title('Average Daily Price by Neighborhood Group')
    ax.set_xlabel('Neighborhood Group')
    ax.set_ylabel('Average Daily Price')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_ylim(0, 300)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            text=f'{height:.2f}',
            xy=(p.get_x() + p.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha='center', va='bottom'
        )

    plt.tight_layout()
    plt.savefig('plot_8_avg_price_by_neighborhood.png')
    plt.clf()
    print("Plot 8 saved successfully.")

    print("\nAll 4 bar chart plots have been saved with labels as PNG files in directory!")

except FileNotFoundError:
    print(f"Error: The file '{file_name}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")