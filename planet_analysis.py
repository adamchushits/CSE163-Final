"""
Adam Chu
CSE 163 AC
Analyzes the ratio of transit duration to orbital period and finds the
smallest range of ratios that contains half of the planets for each type
of host star
"""
import pandas as pd
import numpy as np
import plot_planets_graphs as ppg


def shortest_range_of_50_percent(data: pd.Series) -> pd.Series:
    """
    find the shortest range that contains half of the planet
    """
    data = np.sort(data.to_numpy())
    half = int(np.ceil(len(data) * 0.5))
    range = data[half - 1:] - data[:len(data) - half + 1]
    index_lower_bound = np.argmin(range)
    return pd.Series({"range": data[index_lower_bound + half - 1]
                      - data[index_lower_bound],
                      "lower_bound": data[index_lower_bound],
                      "upper_bound": data[index_lower_bound + half - 1]})


def ratio_analysis(data: pd.DataFrame) -> pd.DataFrame:
    """
    print the shortest range of the ratio of transit duration to orbital
    period containing half of the planets for each type of host star
    """
    data["ratio"] = data["pl_trandur"] / (data["pl_orbper"] * 24)
    ppg.plot_ratio_analysis_graphs(data)
    ratio_summary = (data.groupby("stellar_spectype")
                     ["ratio"].apply(shortest_range_of_50_percent)).unstack()

    return ratio_summary