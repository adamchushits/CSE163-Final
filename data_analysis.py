"""
Adam Chu
CSE 163 AC
This file implements the cleaning and analysis of planets data
"""
import lightkurve as lk
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def analyze_data(data: pd.DataFrame) -> str:
    """
    return the missing summary of the data
    """
    num_columns = len(data.columns)
    num_rows = len(data)
    num_missing = data.isnull().sum().sum()
    mean_missing = data.isnull().mean().mean()
    num_missing_row = data.isnull().any(axis=1).sum() 
    num_missing_col = data.isnull().any(axis=0).sum()
    return (f"Number of columns: {num_columns}"
            + "\n" + f"Number of rows: {num_rows}"
            + "\n" + f"Number of missing values: {num_missing}"
            + "\n" + f"Mean missing values percentage: {mean_missing}"
            + "\n" + f"Missing values row: {num_missing_row}"
            + "\n" + f"Missing values column: {num_missing_col}")


def cleaning_tess_summary_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    clean the tess_summary data
    """
    data = data.rename(columns={data.columns[0]: data.columns[0][1:]})
    data = data.dropna()
    data = data.loc[:, ["tic_id", "Period"]]
    return data


def cleaning_NASA_planet_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    clean the NASA_planet_data
    """
    data = data.loc[data["sy_snum"] == 1, ["pl_name", "pl_orbper",
                                           "pl_orbsmax", "pl_trandur",
                                           "st_rad", "st_teff"]]
    data = data.dropna()
    data = data.groupby("pl_name").agg({"pl_orbper": "mean",
                                        "pl_orbsmax": "mean",
                                        "pl_trandur": "mean",
                                        "st_rad": "mean",
                                        "st_teff": "mean"})
    return data


def cleaned_data_summary(data: pd.Series) -> str:
    """
    return the statistics summary of data
    """
    return (f"{data.name} Description:{data.describe()}")


def set_stellar_type(data: pd.DataFrame) -> str:
    """
    return the spectral type to the star
    """
    if data["st_teff"] < 3900:
        return "M"
    elif data["st_teff"] < 5300:
        return "K"
    elif data["st_teff"] < 6000:
        return "G"
    elif data["st_teff"] < 7300:
        return "F"
    elif data["st_teff"] < 10000:
        return "A"
    elif data["st_teff"] < 33000:
        return "B"
    else:
        return "O"