"""
Adam Chu
CSE 163 AC
Implements data analysis, creates visualizations, and answers the questions
in the project
"""
import ml as ml
import pandas as pd
import lightcurve_analysis as la
import data_analysis as da
import astropy.units as u
import plot_planets_graphs as ppg
import planet_analysis as pa


def main():
    tess_lightcurve_filename = ("hlsp_tess-data-alerts_tess_phot_"
                                + "00307210830-s02_tess_v1_lc.fits")
    tess_TOI_summary_filename = ("hlsp_tess-data-alerts_tess_phot_alert-"
                                + "summary-s01+s02+s03+s04_tess_v9_spoc.csv")
    NASA_planet_filename = "PS_2026.11.05_19.20.58.csv"
    tess_summary_data = pd.read_csv(tess_TOI_summary_filename)
    NASA_planet_data = pd.read_csv(NASA_planet_filename, comment='#')
    lc_data = la.setup_lc_data(tess_lightcurve_filename)

    print("Data Analysis Summary:")
    print(f"Light Curve Data analysis: \n{da.analyze_data(lc_data)}")
    print(f"TESS Summary Data analysis: \n{da.analyze_data
                                           (tess_summary_data)}")
    print(f"NASA Planet Data analysis: \n{da.analyze_data(NASA_planet_data)}")
    NASA_planet_data = da.cleaning_NASA_planet_data(NASA_planet_data)
    tess_summary_data = da.cleaning_tess_summary_data(tess_summary_data)
    print("Cleaned Data Analysis Summary:")
    print(f"Light Curve Data Summary:"
          f"\n{lc_data.apply(da.cleaned_data_summary)}")
    print(f"Cleaned NASA Planet Data Summary:"
          f"\n{NASA_planet_data.apply(da.cleaned_data_summary)}")
    print(f"TESS Summary Data Description:\n"
          f"Number of stars: {len(tess_summary_data['tic_id'].unique())}\n"
          f"Planet period description:\n{tess_summary_data
                                          ['Period'].describe()}")
    lc = la.clean_lc_data(tess_lightcurve_filename)
    la.comparison_of_transit_orbits(lc, tess_summary_data)
    NASA_planet_data['stellar_spectype'] = (NASA_planet_data.apply
                                            (da.set_stellar_type, axis=1))
    ppg.plot_data_analysis_graphs(NASA_planet_data)
    ratio_summary = pa.ratio_analysis(NASA_planet_data)
    print(f"Shortest range of the ratio of transit duration to orbital period "
          f"containing half of the planets for each type of host star:\n"
          f"{ratio_summary}")
    ppg.plot_smallest_range_of_50_percent(ratio_summary)
    sizes = [(50,), (100,), (50, 50), (100, 100)]
    lr = [0.001, 0.01, 0.1]
    max_iters = [500, 1000, 1500]
    model, predictions, test_labels, test_features, mse = ml.predict_model(
                                                    NASA_planet_data,
                                                    learning_rates=lr,
                                                    sizes=sizes,
                                                    max_iters=max_iters)
    accuracy_range = ml.compare_orbital_ranges_prediction(test_labels,
                                                          predictions)
    stored_models, sum_of_runs = ml.mse_trends(NASA_planet_data, runs=10)


if __name__ == "__main__":
    main()