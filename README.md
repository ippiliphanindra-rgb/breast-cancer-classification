# Breast Cancer Classification Using Random Forest

## Overview

This project implements a machine learning model that classifies breast tumors as benign or malignant using the Random Forest algorithm.

The model is trained using the Breast Cancer Wisconsin dataset available in Scikit-learn. It learns patterns from numerical tumor measurements and uses them to predict the tumor classification.

This project demonstrates the complete machine learning workflow, including data preparation, model training, evaluation, saving and prediction.

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Joblib

## Dataset

The project uses the Breast Cancer Wisconsin dataset provided by Scikit-learn.

- Total samples: 569
- Features: 30 numerical measurements
- Classes: Benign and Malignant

## Model

A Random Forest Classifier is used for classification.

The model is configured with:
- 100 decision trees
- Maximum tree depth of 10
- 80% training data
- 20% testing data

## Project Workflow

1. Load the breast cancer dataset.
2. Split the data into training and testing sets.
3. Train the Random Forest classifier.
4. Generate predictions on unseen test data.
5. Evaluate the model using accuracy, precision, recall, F1-score and a confusion matrix.
6. Save the trained model using Joblib.
7. Load the saved model and make predictions on new samples.

## Project Structure

```text
breast-cancer-classification/
├── train_model.py
├── predict.py
├── cancer_model.pkl
├── model_info.pkl
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/ippiliphanindra-rgb/breast-cancer-classification.git
cd breast-cancer-classification
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

This trains the Random Forest classifier, evaluates its performance and saves the trained model.

### 5. Make predictions

```bash
python predict.py
```

This loads the saved model and generates a prediction for a sample from the dataset.

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The evaluation results are printed in the terminal after training.

## Learning Outcomes

- Understanding supervised machine learning
- Training a classification model using Scikit-learn
- Understanding training and testing datasets
- Evaluating classification performance
- Saving and loading trained machine learning models

## Disclaimer

This project is developed for educational purposes only. It is not intended for medical diagnosis or clinical use.
