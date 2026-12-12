# CSE163 Final Project

This project analyzes exoplanet motions through analyzing the orbital period,
find transit-to-orbital ratio for planets of each stellar type, and use machine
learning to predict the orbital distance of planets.

## Environment and Libraries

These coding files was developed using Python 3.14.9 in Visual Studio Code.

Required packages are listed in requirements.txt

Following Python libraries are used and should be installed:
- pandas
- numpy
- matplotlib
- seaborn
- lightkurve
- astropy
- scikit-learn
- astropy.units

## Datasets

This project requires three datasets:

- TESS light curve file for TIC 307210830.
- TESS TOI Target Information.
- NASA Exoplanet Archive Planetary Systems dataset.

These files and datasets are located in exoplanet_data.zip

## File Descriptions

- `main.py` - Import all the files, runs the entire project and generates the results.
- `data_analysis.py` - Clean and explore statistics of data and set stellar type. It is
  import by the main.py.
- `lightcurve_analysis.py` - Set up and clean the light curve data, analyzes light curves
   and determines and compare orbital periods. It is import by the main.py.
- `ml.py` - Trains and evaluates neural network regression models, and find the relationship
  between the accuracy of model and orbital distances of planets. It is import by the main.py.
- `planet_analysis.py` - Analyze the transit-to-orbital ratio of planet and find the shortest
  range of ratio for each type containing half of the planets. It is import by the main.py.
- `plot_planets_graphs.py` - plot all the graphs in this project. It isimport by the main.py.
- `test.py` - Contains tests for the methods.

# Running the Project

1. Download or clone the repository.
2. Download and extract the Exoplanet_data.zip
3. Open a terminal
4. Install the required libraries.
5. Move all datasets in the same folder with Python files.
6. Change the file name or the filename called in my 'main.py' to ensure it could find the file.
7. Run the `main.py` file
8. Test the code by running the `test.py` file
