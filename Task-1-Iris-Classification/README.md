# Iris Flower Classification

## Overview
This project uses the classic Iris dataset to build a machine learning model that classifies iris flowers into three species: setosa, versicolor, and virginica. The workflow includes data loading, visualization, model training, evaluation, and saving output plots.

## How to Run

1. **Install Requirements**
     - Make sure you have Python 3.7+ installed.
     - Install dependencies from the root directory:
     
         pip install -r ../requirements.txt

2. **Run the Script**
     - From this directory, run:
     
         python iris_classification.py

3. **Outputs**
     - Plots and results will be saved in the `outputs/` folder:
         - `sepal_scatter.png`: Scatter plot of sepal length vs width by species
         - `histograms.png`: Histograms of all features
     - Evaluation metrics (accuracy, precision, confusion matrix) will be printed in the terminal.

## Notes
- No dataset download is required; the Iris dataset is loaded automatically from scikit-learn.
- The script is self-contained and does not require any arguments.
