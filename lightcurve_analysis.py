"""
Adam Chu
CSE 163 AC
Clean and implement the analysis of the light curve data
"""
import astropy as astr
import astropy.units as u
import lightkurve as lk
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import plot_planets_graphs as ppg


def setup_lc_data(filename: str) -> pd.DataFrame:
    """
    Set up and return the dataframe from the filename of lc file
    """
    with astr.io.fits.open(filename) as Raw_data:
        data = Raw_data[1].data
        df = pd.DataFrame(data)
    return df


def transit_orbit(lc: lk.LightCurve) -> tuple:
    """
    Return the transit orbit from the light curve of my target system
    """
    period = np.linspace(1, 20, 10000)
    bls = lc.to_periodogram('bls', period=period, frequency_factor=500)
    bls.plot(title='BLS Periodogram', xlabel='Period (days)', ylabel='Power')
    plt.savefig("first_BLS_Periodogram.png")
    planet_A_period = bls.period_at_max_power
    print("Analysis of planets orbital periods:")
    print(f"Planet A Period: {planet_A_period}ays")
    planet_A_t0 = bls.transit_time_at_max_power
    planet_A_duration = bls.duration_at_max_power
    planet_A_mask = bls.get_transit_mask(period=planet_A_period,
                                         transit_time=planet_A_t0,
                                         duration=planet_A_duration)
    masked_lc = lc[~planet_A_mask]
    bls = masked_lc.to_periodogram('bls', period=period, frequency_factor=500)
    bls.plot(title='BLS Periodogram', xlabel='Period (days)', ylabel='Power')
    plt.savefig("second_BLS_Periodogram.png")
    planet_B_period = bls.period_at_max_power
    print(f"Planet B Period: {planet_B_period}ays")
    planet_B_t0 = bls.transit_time_at_max_power
    planet_B_duration = bls.duration_at_max_power
    planet_B_mask = bls.get_transit_mask(period=planet_B_period,
                                         transit_time=planet_B_t0,
                                         duration=planet_B_duration)
    combined_masked_lc = masked_lc[~planet_B_mask]
    bls = combined_masked_lc.to_periodogram('bls', period=period,
                                            frequency_factor=500)
    bls.plot(title='BLS Periodogram', xlabel='Period (days)', ylabel='Power')
    plt.savefig("Third_BLS_Periodogram.png")
    planet_C_period = bls.period_at_max_power
    print(f"Planet C Period: {planet_C_period}ays")
    return planet_A_period, planet_B_period, planet_C_period


def clean_lc_data(filename: str) -> lk.LightCurve:
    """
    Clean and normalize the light curve data
    """
    lc = lk.read(filename)
    lc.remove_nans()
    print(type(lc))
    ppg.plot_light_curve(lc)
    lc.flatten(window_length=901).remove_outliers()
    lc.normalize()
    return lc


def comparison_of_transit_orbits(lc: lk.LightCurve,
                             tess_summary_data: pd.DataFrame) -> None:
    """
    Compare the measured and documented transit orbits
    """
    measured_transit_orbit = sorted(transit_orbit(lc))
    documented_transit_orbit = sorted(tess_summary_data
                                      [tess_summary_data['tic_id']
                                       == 307210830]['Period'].to_list())
    measured_transit_orbit = [period.to_value(u.day) 
                              for period in measured_transit_orbit]
    ppg.plot_transit_orbit_comparison(measured_transit_orbit,
                                      documented_transit_orbit)