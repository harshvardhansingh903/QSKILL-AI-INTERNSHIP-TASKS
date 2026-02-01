# SMS Spam Detector

## Overview
This project builds a machine learning model to classify SMS messages as spam or ham (not spam). It demonstrates text preprocessing, feature extraction, model training, and evaluation.

## How to Run

1. **Install Requirements**
    - Make sure you have Python 3.7+ installed.
    - Install dependencies from the root directory:
     
      pip install -r ../requirements.txt

2. **Prepare the Dataset**
    - Place a file named `spam.csv` in this directory. You can use the provided sample or download a larger dataset (e.g., from the UCI Machine Learning Repository).
    - The CSV must have two columns: `label` ("ham" or "spam") and `text` (the message).

3. **Run the Script**
    - From this directory, run:
     
      python spam_detector.py

4. **Outputs**
    - The confusion matrix plot will be saved in the `outputs/` folder as `confusion_matrix.png`.
    - Evaluation metrics (accuracy, precision, recall, F1 score, confusion matrix) will be printed in the terminal.

## Notes
- The script will automatically download required NLTK resources on first run.
- For best results, use a larger dataset.
