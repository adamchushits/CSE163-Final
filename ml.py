"""
Adam Chu
CSE 163 AC
Create a model to predict the orbital distance of a planet based on the
stellar radius and the ratio of the transit duration to the orbital period
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
import plot_planets_graphs as ppg


def find_models(train_features: pd.DataFrame, train_labels: pd.Series,
                learning_rates: list[float], sizes: list[tuple],
                max_iters: list[int]) -> MLPRegressor:
    """
    given the list of training hyperparameters, return the best model
    based on their accuracy
    """
    (fit_features, val_features,
     fit_labels, val_labels) = train_test_split(train_features, train_labels,
                                                test_size=0.2)
    best_mse = float("inf")
    for learning_rate in learning_rates:
        for max_iter in max_iters:
            for size in sizes:
                mlp = MLPRegressor(hidden_layer_sizes=size,
                                   learning_rate_init=learning_rate,
                                   max_iter=max_iter)
                model = mlp.fit(fit_features, fit_labels)
                predictions = model.predict(val_features)
                mse = mean_squared_error(val_labels, predictions)
                if mse < best_mse:
                    selected_model = model
                    best_mse = mse
                    selected_hyperparameters = (learning_rate, size, max_iter)
    print(f"Selected hyperparameters: learning_rate="
          f"{selected_hyperparameters[0]}, "
          f"size ={selected_hyperparameters[1]}, "
          f"max_iter={selected_hyperparameters[2]}")
    return selected_model


def predict_model(data: pd.DataFrame, learning_rates: list[float] = [0.001],
                  sizes: list[tuple] = [(100,)],
                  max_iters: list[int] = [1000]) -> tuple:
    """
    given the data, return the model that predicts the orbital distance of
    planets, predictions of the model, testing labels, testing features, and
    mean squared error
    """
    features = data.loc[:, ['st_rad', 'ratio']]
    labels = data['pl_orbsmax']
    (train_features, test_features,
     train_labels, test_labels) = train_test_split(features, labels,
                                                   test_size=0.2,
                                                   random_state=42)
    model = find_models(train_features, train_labels, learning_rates,
                        sizes, max_iters )

    predictions = model.predict(test_features)
    mse = mean_squared_error(test_labels, predictions)
    print(f'Mean Sqaured Error: {mse}')
    return model, predictions, test_labels, test_features, mse


def predicts_selected_orbs(test_labels: pd.Series, predictions: np.ndarray,
                           orb_dist_range: tuple) -> None:
    """
    given the expectation, prediction, and filter of smallest orbital
    distance, print the mean squared error of the prediction in the
    selected range
    """
    mask = orb_dist_range[0] < test_labels < orb_dist_range[1]
    mse = mean_squared_error(test_labels[mask], predictions[mask])
    print(f'Mean Sqaured Error: {mse}')


def compare_orbital_ranges_prediction(test_labels: pd.Series,
                                      prediction: np.ndarray) -> pd.DataFrame:
    """
    find the mean squared error of the model for 5 qunatiles of planets'
    orbital distance ranges
    """
    accuracy = []
    ranges = test_labels.quantile([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for high, low in zip(ranges.iloc[1:], ranges.iloc[:-1]):
        orb_dist_range = f"( {low:.2f} - {high:.2f} )"
        mask = (test_labels > low) & (test_labels < high)
        if mask.any():
            mse = mean_squared_error(test_labels[mask], prediction[mask])
        else:
            mse = float("nan")
        low = high
        accuracy.append({"orbital_distance_range": orb_dist_range,
                         "mse": mse})
    accuracy_df = pd.DataFrame(accuracy)
    ppg.plot_orbital_ranges_accuracy(accuracy_df)
    return accuracy_df


def mse_trends(data: pd.DataFrame, learning_rates: list[float] = [0.01],
                  sizes: list[tuple] = [(100, 100)],
                  max_iters: list[int] = [500],
                  runs: int = 5) -> tuple:
    """
    Find the trend of mean squared error of model for 5 quantiles of
    planet's orbital distance ranges
    """
    sum_of_runs = pd.DataFrame()
    stored_models = {"models": [], "predictions": [], "test_labels": [],
                     "test_features": [], "mse": []}
    for i in range(runs):
        (model, predictions, test_labels, test_features,
         mse) = predict_model(data, learning_rates, sizes, max_iters)
                                                        
        accuracy_range = compare_orbital_ranges_prediction(test_labels,
                                                           predictions)
        sum_of_runs["mse" + str(i)] = accuracy_range["mse"]
        stored_models["models"].append(model)
        stored_models["predictions"].append(predictions)
        stored_models["test_labels"].append(test_labels)
        stored_models["test_features"].append(test_features)
    sum_of_runs["mean_mse"] = sum_of_runs.mean(axis=1)
    sum_of_runs.index = accuracy_range["orbital_distance_range"]
    ppg.plot_mse_trends(sum_of_runs, runs)
    print(f"Mean MSE over {runs} runs: {sum_of_runs}")
    return stored_models, sum_of_runs