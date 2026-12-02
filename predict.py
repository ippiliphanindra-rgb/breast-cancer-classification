
import joblib
import numpy as np

# Load your trained model
model = joblib.load("cancer_model.pkl")

# Load feature information
info = joblib.load("model_info.pkl")

# Load the original dataset to obtain a real sample
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

# Use a sample from the dataset
sample = data.data[0].reshape(1, -1)

# Make a prediction
prediction = model.predict(sample)[0]

# Get prediction probabilities
probabilities = model.predict_proba(sample)[0]

# Display the result
result = info["target_names"][prediction]

print("Prediction:", result)

print("\nPrediction Probabilities:")

for name, probability in zip(
    info["target_names"],
    probabilities
):
    print(f"{name}: {probability * 100:.2f}%")

