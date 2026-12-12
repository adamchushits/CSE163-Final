"""
Adam Chu
CSE 163 AC
Test the returned strings from the EDA functions
"""
from unittest import result
import numpy as np
from astropy.utils import data
import pandas as pd
import data_analysis as da
import ml as ml
import planet_analysis as pa
import lightcurve_analysis as la
from sklearn.metrics import mean_squared_error


def test_some_missing_values() -> None:
    """
    test the case where there are some missing values in the DataFrame.
    """
    data = pd.DataFrame({
        "A": [1, 2, 3, 4],
        "B": [None, 20, None, 40],
        "C": [None, None, None, 4],
    })
    expected = (
        "Number of columns: 3\n"
        "Number of rows: 4\n"
        "Number of missing values: 5\n"
        "Mean missing values percentage: 0.4166666666666667\n"
        "Missing values row: 3\n"
        "Missing values column: 2"
    )
    assert (da.analyze_data(data) == expected)


def test_no_missing_values() -> None:
    """
    test the case where there are no missing values in the DataFrame.
    """
    data = pd.DataFrame({"A": [0, 1, 2], "B": [3, 0, 5]})
    expected = (
        "Number of columns: 2\n"
        "Number of rows: 3\n"
        "Number of missing values: 0\n"
        "Mean missing values percentage: 0.0\n"
        "Missing values row: 0\n"
        "Missing values column: 0"
    )
    assert (da.analyze_data(data) == expected)


def check_data_summary(data: pd.Series, values: list) -> None:
    """
    Format known statistics to compare with the returned summary.
    """
    expected_stats = pd.Series(
        values,
        index=["count", "mean", "std", "min", "25%", "50%",
                "75%", "max"],
        name=data.name,
        dtype=float,
    )
    expected = f"{data.name} Description:{expected_stats}"
    assert (da.cleaned_data_summary(data) == expected)


def test_statistics() -> None:
    """
    test cleaned data summary with a simple series.
    """
    data = pd.Series([2, 4, 6], name="orbital_period")
    check_data_summary(data, [3, 4, 2, 2, 3, 4, 5, 6])
    new_data = pd.Series([7, 7, 7, 7], name="ratio")
    check_data_summary(new_data, [4, 7, 0, 7, 7, 7, 7, 7])


def test_set_stellar_type() -> None:
    """
    Test stellar types and temperature boundaries.
    """
    temperatures = [
        3000, 4500, 5500, 6500, 8500, 15000, 40000,
        3899.9, 3900, 5299.9, 5300, 5999.9, 6000,
        7299.9, 7300, 9999.9, 10000, 32999.9, 33000
    ]
    expected = [
        "M", "K", "G", "F", "A", "B", "O",
        "M", "K", "K", "G", "G", "F",
        "F", "A", "A", "B", "B", "O"
    ]
    for i in range(len(temperatures)):
        data = pd.Series({"st_teff": temperatures[i]})
        result = da.set_stellar_type(data)
        assert result == expected[i]


def test_ratio_analysis() -> None:
    """
    Test the ratio analysis function
    """
    data = pd.DataFrame({
        "pl_trandur": [1, 2, 3, 4, 5, 6, 1, 3, 5],
        "pl_orbper": [10, 20, 30, 40, 50, 60, 10, 30, 50],
        "stellar_spectype": ["G", "G", "K", "K", "M", "M", "G", "K", "M"]
    })
    result = pa.ratio_analysis(data)
    expected_ratios = pd.Series([(0.1 / 24) for i in range(len(data))])

    print(data)
    for ratio, expected in zip(data["ratio"], expected_ratios):
        assert (ratio == expected)
    expected_ranges = {
        "G": {"range": 0, "lower_bound": 1 / 240, "upper_bound": 1 / 240},
        "K": {"range": 0, "lower_bound": 1 / 240, "upper_bound": 1 / 240},
        "M": {"range": 0, "lower_bound": 1 / 240, "upper_bound": 1 / 240},
    }
    print(result)
    for star_type in expected_ranges:
        assert result.loc[star_type]["range"] == (expected_ranges[star_type]
                                                  ["range"])
        assert result.loc[star_type]["lower_bound"] == (expected_ranges
                                                        [star_type]
                                                        ["lower_bound"])
        assert result.loc[star_type]["upper_bound"] == (expected_ranges
                                                        [star_type]
                                                        ["upper_bound"])


def test_cleaning_NASA_planet_data() -> None:
    """
    #Test the cleaning of NASA planet data
    """
    data = pd.DataFrame({
        "pl_name": ["t", "e", "s", "T", "S"],
        "pl_orbsmax": [1, 2, 3, 4, 5],
        "pl_orbper": [10, 20, 30, 40, 50],
        "pl_trandur": [1, 2, 3, 4, 5],
        "st_teff": [3000, 4000, 5000, 6000, 7000],
        "st_rad": [1000, 2000, 3000, 4000, 5000],
        "sy_snum": [1, 1, 1, 1, 1]
        })
    cleaned_data = da.cleaning_NASA_planet_data(data)
    assert cleaned_data.shape[0] == data.shape[0]
    assert cleaned_data.shape[1] == (data.shape[1] - 2)
    assert all(col in cleaned_data.columns for col in ["pl_orbsmax",
                                                       "pl_orbper",
                                                       "pl_trandur",
                                                       "st_teff",
                                                       "st_rad"])
    same_data = data.copy()
    same_data["trash"] = [1, 1, 2, 2, 3]
    cleaned_same_data = da.cleaning_NASA_planet_data(same_data)
    assert cleaned_same_data.shape[1] == (same_data.shape[1] - 3)
    assert all(col in cleaned_same_data.columns for col in ["pl_orbsmax",
                                                            "pl_orbper",
                                                            "pl_trandur",
                                                            "st_teff",
                                                            "st_rad"])
    diff_data = data.copy()
    diff_data["sy_snum"] = [2, 2, 2, 2, 2]
    cleaned_diff_data = da.cleaning_NASA_planet_data(diff_data)
    assert cleaned_diff_data.shape[0] == 0
    assert cleaned_diff_data.shape[1] == (diff_data.shape[1] - 2)
    assert all(col in cleaned_diff_data.columns for col in ["pl_orbsmax",
                                                            "pl_orbper",
                                                            "pl_trandur",
                                                            "st_teff",
                                                            "st_rad"])
    new_data =     data = pd.DataFrame({
        "pl_name": ["t", "e", "s", "T", "S", "a", "b", "c"],
        "pl_orbsmax": [1, 2, 3, 4, 5, np.nan, 0, 6],
        "pl_orbper": [10, 20, 30, 40, 50, 1, np.nan, 60],
        "pl_trandur": [1, 2, 3, 4, 5, 6, 7, 8],
        "st_teff": [3000, 4000, 5000, 6000, 7000, 8, 9, 10],
        "st_rad": [1000, 2000, 3000, 4000, 5000, 6, 7, np.nan],
        "sy_snum": [1, 1, 1, 1, 1, 1, 1, 1]
        })
    cleaned_new_data = da.cleaning_NASA_planet_data(new_data)
    assert cleaned_new_data.shape[0] == (new_data.shape[0] - 3)
    assert cleaned_new_data.shape[1] == (new_data.shape[1] - 2)
    assert all(col in cleaned_new_data.columns for col in ["pl_orbsmax",
                                                           "pl_orbper",
                                                           "pl_trandur",
                                                           "st_teff",
                                                           "st_rad"])


def test_cleaning_tess_summary_data() -> None:
    """
    #Test the cleaning of TESS summary data
    """
    data = pd.DataFrame({
         "#tic_id": [1, 1, 2, 3],
         "Period": [5, 6, 7, 8],
         "9": [10, 11, 12, 13]
        })
    cleaned_data = da.cleaning_tess_summary_data(data)
    assert cleaned_data.shape[0] == data.shape[0]
    assert cleaned_data.shape[1] == 2
    assert all(col in cleaned_data.columns for col in ["tic_id", "Period"])

    new_data = pd.DataFrame({
         "#tic_id": [np.nan, 1, 2, 3],
         "Period": [5, np.nan, np.nan, 8],
         "9": [10, 11, 12, np.nan]
        })
    new_cleaned_data = da.cleaning_tess_summary_data(new_data)
    assert new_cleaned_data.shape[0] == 0
    assert cleaned_data.shape[1] == 2
    assert all(col in cleaned_data.columns for col in ["tic_id", "Period"])


def test_predict_model() -> None:
    """
    Test the predict_model function with a small dataset.
    """
    data = pd.DataFrame({
        "st_rad": [1, 2, 3, 4, 5],
        "ratio": [0.1, 0.2, 0.3, 0.4, 0.5],
        "pl_orbsmax": [10, 20, 30, 40, 50]
    })
    (model, expected_predictions,
     test_labels, test_features, expected_mse) = ml.predict_model(data)
    predictions = model.predict(test_features)
    assert predictions == expected_predictions
    mse = ml.mean_squared_error(test_labels, predictions)
    assert expected_mse == mse


def test_mse_trends_small() -> None:
    """
    Test the mse trend method with small data set
    """
    data = pd.DataFrame({
        "st_rad": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "ratio": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "pl_orbsmax": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    })
    runs = 3
    stored_values, sum_of_runs = ml.mse_trends(data, runs=runs)
    for i in range(runs):
        test_labels = stored_values["test_labels"][i]
        predictions = stored_values["predictions"][i]
        accuracy_range = ml.compare_orbital_ranges_prediction(test_labels,
                                                              predictions)
        accuracy_range.index = accuracy_range["orbital_distance_range"]
        assert accuracy_range["mse"].equals(sum_of_runs[f"mse{i}"])
    assert sum_of_runs["mean_mse"].equals(sum_of_runs.mean(axis=1))


def test_mse_trends() -> None:
    """
    Test the mse trend method
    """
    data = pd.DataFrame({
        "st_rad": [1 + i / 100 for i in range(100)],
        "ratio": [0.01 + i / 1000 for i in range(100)],
        "pl_orbsmax": range(1, 101),
    })
    runs = 3
    stored_values, sum_of_runs = ml.mse_trends(data, runs=runs)

    for i in range(runs):
        test_labels = stored_values["test_labels"][i]
        predictions = stored_values["predictions"][i]
        accuracy_range = ml.compare_orbital_ranges_prediction(test_labels,
                                                              predictions)
        accuracy_range.index = accuracy_range["orbital_distance_range"]
        assert accuracy_range["mse"].equals(sum_of_runs[f"mse{i}"])
    assert sum_of_runs["mean_mse"].equals(sum_of_runs.mean(axis=1))


def main():
    test_some_missing_values()
    test_no_missing_values()
    test_statistics()
    test_set_stellar_type()
    test_ratio_analysis()
    test_cleaning_NASA_planet_data()
    test_cleaning_tess_summary_data()
    test_predict_model()
    test_mse_trends_small()
    test_mse_trends()
    print("All tests passed!")


if __name__ == '__main__':
    main()
