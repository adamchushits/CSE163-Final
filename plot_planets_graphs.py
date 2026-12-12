"""
Adam Chu
CSE 163 AC
Create visualizations of the planets data
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk


def plot_light_curve(lc: lk.LightCurve) -> None:
    """
    plot the light curve
    """
    lc.plot(label='PDCSAP Flux')
    plt.title("TESS Light Curve")
    plt.xlabel("Time (BTJD)")
    plt.ylabel("Normalized Flux")
    plt.savefig("TESS_Light_Curve.png")


def plot_transit_orbit_comparison(measured_transit_orbit: list[float],
                                  documented_transit_orbit: 
                                  list[float]) -> None:
    """
    plot the analyzed orbital period and published orbital period
    """
    plt.figure()
    x = np.arange(3)
    width = 0.35
    planet_names = ['Planet A', 'Planet B', 'Planet C']
    fig, ax = plt.subplots()
    sns.barplot(ax=ax, x=x - 0.2, y=measured_transit_orbit, color='blue',
                width=width, native_scale=True, label='Measured')
    sns.barplot(ax=ax, x=x + 0.2, y=documented_transit_orbit, color='red',
                width=width, native_scale=True, label='Documented')
    ax.set_title("Measured vs Documented Transit Orbits")
    ax.set_xticks(x)
    ax.set_xticklabels(planet_names)
    ax.set_ylabel("Period (days)")
    ax.legend(title="Orbit Type")
    plt.savefig("Measured_vs_Documented_Transit_Orbits.png")
    plt.figure()
    period_diff = []
    for measured, documented in zip(measured_transit_orbit,
                                    documented_transit_orbit):
        period_diff.append(abs(measured - documented))
    plt.figure()
    sns.relplot(x=planet_names, y=period_diff,
                hue=[f"Planet A: {documented_transit_orbit[0]:.3f} days",
                     f"Planet B: {documented_transit_orbit[1]:.3f} days",
                     f"Planet C: {documented_transit_orbit[2]:.3f} days"],)
    plt.xlabel("Planets")
    plt.ylabel("Period Difference (days)")
    plt.title("Transit Orbit Period Difference")
    plt.savefig("Transit_Orbit_Period_Difference.png", bbox_inches="tight")


def plot_stellar_type_distribution(data: pd.DataFrame) -> None:
    """
    plot the number of planet by stellar type
    """
    plt.figure()
    sns.countplot(x='stellar_spectype', data=data,
                  order=['O', 'B', 'A', 'F', 'G', 'K', 'M'])
    plt.title("Stellar Type Distribution")
    plt.xlabel("Stellar Type")
    plt.ylabel("Count")
    plt.savefig("Stellar_Type_Distribution.png")


def plot_transit_duration_vs_orbital_period(data: pd.DataFrame) -> None:
    """
    plot the transit duration vs orbital period
    """
    types = ["O", "B", "A", "F", "G", "K", "M"]
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    for ax, star_type in zip(axes.flat, types):
        subset = data.loc[data["stellar_spectype"] == star_type]
        sns.scatterplot(ax=ax, data=subset, x="pl_orbper", y="pl_trandur")
        ax.set_title(f"Type {star_type}")
        ax.set_xlabel("Orbital Period (days)")
        ax.set_ylabel("Transit Duration (hours)")
    fig.savefig("transit Duration vs orbital Period.png", bbox_inches="tight")


def plot_ratio_distribution(data: pd.DataFrame) -> None:
    """
    plot the distribution of transit duration to orbital period ratio by
    stellar type
    """
    data["ratio"] = data["pl_trandur"] / (data["pl_orbper"] * 24)
    plt.figure()
    sns.displot(data=data, x="ratio", col="stellar_spectype", bins=50,
                kind="hist", log_scale=True, facet_kws={"sharex": False,
                                                        "sharey": False})
    plt.savefig("ratio_histogram.png")


def plot_data_analysis_graphs(data: pd.DataFrame) -> None:
    """
    plot the analysis graphs of the data
    """
    plot_stellar_type_distribution(data)
    plot_transit_duration_vs_orbital_period(data)
    plot_ratio_distribution(data)


def plot_smallest_range_of_50_percent(ratio_summary: pd.DataFrame) -> None:
    """
    plot the shortest range of the ratio of transit duration to orbital
    period containing half of the planets for each spectral type of host star
    """
    plt.figure()
    fig, ax = plt.subplots()
    ax.hlines(ratio_summary.index, ratio_summary["lower_bound"],
              ratio_summary["upper_bound"])
    ax.scatter(ratio_summary["lower_bound"], ratio_summary.index, marker='|')
    ax.scatter(ratio_summary["upper_bound"], ratio_summary.index, marker='|')
    ax.set_xlabel("Ratio")
    ax.set_ylabel("Host Stellar Type")
    ax.set_title("Shortest Range of 50% of Planets by Stellar Type")
    ax.legend()
    fig.savefig("shortest_range_of_50_percent.png", bbox_inches="tight")


def plot_ratio_analysis_graphs(data: pd.DataFrame) -> None:
    """
    plot the ratio analysis graphs
    """
    plt.figure()
    fig, ax = plt.subplots()
    sns.boxplot(data=data, x="stellar_spectype", y="ratio", ax=ax,
                fliersize=2)
    plt.title("Distribution of Transit Duration to Orbital Period Ratio"
    "by Stellar Type")
    plt.xlabel("Host Stellar Type")
    plt.ylabel("Ratio")
    fig.savefig("ratio_distribution.png", bbox_inches="tight")


def plot_orbital_ranges_accuracy(data: pd.DataFrame) -> None:
    """
    plot the accuracy of the prediction in different orbital distance ranges
    """
    plt.figure()
    """
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.catplot(data=data, x="orbital_distance_range", y="mse")
    """
    g = sns.catplot(data=data, x="orbital_distance_range", y="mse",
                    legend=False)
    plt.xticks(rotation=45, ha="right")
    plt.title("Accuracy of Prediction by Orbital Distance Range")
    plt.xlabel("Orbital Distance Range")
    plt.ylabel("Accuracy in Mean Squared Error")
    plt.savefig("accuracy_ranges.png")


def plot_mse_trends(data: pd.DataFrame, runs: int) -> None:
    """
    Plot the mean squared error of the model for 5 quantiles of planets'
    orbital distances, with multiple trials
    """
    trials = data.loc[:, "mse0":f"mse{runs-1}"].T
    trials.index = range(1, runs + 1) 
    ax = trials.plot(marker="o", xticks=trials.index, xlabel="Trials",
                     ylabel="MSE")
    ax.legend(title="Orbital Distance Range")
    plt.savefig("mse_trends.png", bbox_inches="tight")