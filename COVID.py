# %% [markdown]
# COVID-19 Global Data Tracker

This Jupyterstyle notebook guides learners through building a COVID-19 global data tracker using the Our World in Data CSV (owid-covid-data.csv);
It includes data loading, cleaning, EDA, visualizations, and optional choropleth mapping ;
# %% [markdown]
## 0. Setup & Imports

Run this cell first to import libraries. Install any missing packages using `pip install` (uncomment the pip lines if needed);

# %%
# Uncomment and run if you need to install packages
# !pip install pandas matplotlib seaborn plotly geopandas pycountry

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt2
import seaborn as sns
import plotly.express as px

# Matplotlib settings
plt.rcParams['figure.figsize'] = (12,6)
plt.rcParams['axes.grid'] = True
sns.set_style('whitegrid')

# %% [markdown]
## 1. Data Loading

Place `owid-covid-data.csv` in a `data/` folder (or change `DATA_PATH` below);

# %%
DATA_PATH = 'C:\xampp\htdocs\COVID\owid-covid-data.csv'  # change if your CSV is in a different location

def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found at {path}. Download 'owid-covid-data.csv' and place it there.")
    df = pd.read_csv(path)
    return df

# Load
try:
    df = load_data()
    print('Loaded', df.shape, 'rows/cols')
except FileNotFoundError as e:
    print(str(e))

# %% [markdown]
## 2. Quick Exploration

Run basic checks to understand the data.

# %%
# show columns and head
print(df.columns.tolist())
display(df.head())

# missing value summary
missing = df.isnull().sum().sort_values(ascending=False)
print('\nTop missing counts:')
print(missing.head(15))

# basic dtypes and date conversion
print('\nConverting date column to datetime...')
df['date'] = pd.to_datetime(df['date'])
print(df.dtypes[['location','date']])

# %% [markdown]
## 3. Cleaning & Preparation

Functions to prepare data per-country and fill missing numeric series.

# %%
def prepare_country_df(df, country, fill_method='ffill'):
    """Filter for a country and prepare time series: convert date, sort, fill numeric nans."""
    cdf = df[df['location'] == country].copy()
    if cdf.empty:
        raise ValueError(f"No data for {country}")
    cdf = cdf.sort_values('date')
    # list of numeric columns we care about
    numeric_cols = ['total_cases','new_cases','total_deaths','new_deaths',
                    'total_vaccinations','people_vaccinated','people_fully_vaccinated',
                    'population']
    for col in numeric_cols:
        if col in cdf.columns:
            if fill_method == 'ffill':
                cdf[col] = cdf[col].fillna(method='ffill')
            elif fill_method == 'interpolate':
                cdf[col] = cdf[col].interpolate()
            else:
                cdf[col] = cdf[col].fillna(0)
    return cdf

# Example: prepare Kenya and USA (change or expand list)
countries_of_interest = ['Kenya','United States','India']
country_dfs = {}
for c in countries_of_interest:
    try:
        country_dfs[c] = prepare_country_df(df, c)
        print(c, '->', country_dfs[c].shape)
    except ValueError as e:
        print(e)

# %% [markdown]
## 4. Exploratory Data Analysis (EDA)

### 4.1 - Plot total cases over time for selected countries

# %%
def plot_total_cases(countries, country_dfs):
    plt.figure()
    for c in countries:
        cdf = country_dfs.get(c)
        if cdf is None: continue
        plt.plot(cdf['date'], cdf['total_cases'], label=c)
    plt.ylabel('Total cases')
    plt.xlabel('Date')
    plt.title('Total COVID-19 Cases Over Time')
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_total_cases(countries_of_interest, country_dfs)

# %% [markdown]
### 4.2 - Plot new daily cases (smoothed 7-day) comparison

# %%
def plot_new_cases_smoothed(countries, country_dfs, window=7):
    plt.figure()
    for c in countries:
        cdf = country_dfs.get(c)
        if cdf is None: continue
        series = cdf['new_cases'].rolling(window, min_periods=1).mean()
        plt.plot(cdf['date'], series, label=c)
    plt.ylabel('7-day avg new cases')
    plt.xlabel('Date')
    plt.title('Smoothed New Cases (7-day)')
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_new_cases_smoothed(countries_of_interest, country_dfs)

# %% [markdown]
### 4.3 - Death rate calculation and plot

# %%
def add_death_rate(cdf):
    if 'total_deaths' in cdf.columns and 'total_cases' in cdf.columns:
        cdf['death_rate'] = cdf['total_deaths'] / cdf['total_cases']
    else:
        cdf['death_rate'] = np.nan
    return cdf

for c in countries_of_interest:
    dfc = country_dfs.get(c)
    if dfc is not None:
        country_dfs[c] = add_death_rate(dfc)

# plot
plt.figure()
for c in countries_of_interest:
    cdf = country_dfs.get(c)
    if cdf is None: continue
    plt.plot(cdf['date'], cdf['death_rate'], label=c)
plt.title('Death rate (total_deaths / total_cases) over time')
plt.ylabel('Death rate')
plt.xlabel('Date')
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
## 5. Top Countries Bar Chart (latest date)

# %%
def top_countries_by(metric='total_cases', top_n=15, as_of_date=None):
    dff = df.copy()
    if as_of_date is not None:
        dff = dff[dff['date'] == pd.to_datetime(as_of_date)]
    latest = dff.sort_values('date').groupby('location').last().reset_index()
    if metric not in latest.columns:
        raise ValueError(f"Metric {metric} not found")
    top = latest.nlargest(top_n, metric)[['location', metric]]

    plt.figure(figsize=(10,6))
    sns.barplot(data=top, x=metric, y='location')
    plt.title(f'Top {top_n} countries by {metric} (latest)')
    plt.xlabel(metric)
    plt.ylabel('Country')
    plt.tight_layout()
    plt.show()

# Example
top_countries_by('total_cases', top_n=10)

# %% [markdown]
## 6. Vaccination Progress

# %%
def plot_vaccinations(countries, country_dfs):
    plt.figure()
    for c in countries:
        cdf = country_dfs.get(c)
        if cdf is None: continue
        if 'total_vaccinations' in cdf.columns:
            plt.plot(cdf['date'], cdf['total_vaccinations'], label=c)
    plt.title('Total vaccinations over time')
    plt.xlabel('Date')
    plt.ylabel('Total vaccinations')
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_vaccinations(countries_of_interest, country_dfs)

# %% [markdown]
### 6.1 - Percent vaccinated (people_vaccinated / population)

# %%
for c in countries_of_interest:
    cdf = country_dfs.get(c)
    if cdf is None: continue
    if 'people_vaccinated' in cdf.columns and 'population' in cdf.columns:
        cdf['pct_vaccinated'] = 100 * cdf['people_vaccinated'] / cdf['population']

plt.figure()
for c in countries_of_interest:
    cdf = country_dfs.get(c)
    if cdf is None: continue
    if 'pct_vaccinated' in cdf.columns:
        plt.plot(cdf['date'], cdf['pct_vaccinated'], label=c)
plt.title('% of population with at least one vaccine dose')
plt.xlabel('Date')
plt.ylabel('% vaccinated')
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
## 7. Optional: Choropleth Map (latest totals)

# %%
def choropleth_latest(metric='total_cases'):
    latest = df.sort_values('date').groupby('location').last().reset_index()
    if 'iso_code' not in latest.columns:
        raise ValueError('Dataset missing iso_code column required for choropleth')
    fig = px.choropleth(latest, locations='iso_code', color=metric,
                        hover_name='location',
                        projection='natural earth',
                        title=f'Global {metric} (latest)')
    fig.show()

# Example (uncomment to run)
# choropleth_latest('total_cases')

# %% [markdown]
## 8. Insights & Reporting

# %% [markdown]
Write 3-5 key insights here based on produced charts. Example template:

1. Countries A, B, and C had the highest total cases as of [latest date].
2. Country X shows a large vaccination rollout, reaching Y% of the population by [date].
3. Death rates decreased/increased during certain waves — check specific dates and annotate plots.
