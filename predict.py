import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

# --- 1. Load the Saved Model ---
print("Loading saved model: random_forest_model.joblib")
try:
    model = joblib.load('random_forest_model.joblib')
except FileNotFoundError:
    print("Error: random_forest_model.joblib not found.")
    print("Please run train_model.py first to create the model.")
    exit()

# --- 2. Load Data to get a Test Sample ---
# We need to load the original data to get a sample to predict.
print("Loading features_dataset.pkl to get test data...")
try:
    df = pd.read_pickle('features_dataset.pkl')
except FileNotFoundError:
    print("Error: features_dataset.pkl not found.")
    exit()

# --- 3. Prepare a Sample for Prediction ---
# We must split the data exactly as we did in training
# to ensure we are predicting on a sample from the test set.
X = np.vstack(df['features'].values)
y = df['expression']

# Use the same split parameters as train_model.py
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Reset index of y_test so we can use iloc[n]
y_test = y_test.reset_index(drop=True)

# --- 4. Make a Single Prediction ---
# Let's pick the 10th item from our test set
sample_index = 10
sample_features = X_test[sample_index]
sample_true_label = y_test.iloc[sample_index]

# The model expects a 2D array, so we reshape our 1D sample
sample_features_reshaped = sample_features.reshape(1, -1)

# Make the prediction
prediction = model.predict(sample_features_reshaped)

# Get the probability of the prediction (optional)
probabilities = model.predict_proba(sample_features_reshaped)
confidence = np.max(probabilities) * 100

print("\n--- Single Prediction Result ---")
print(f"Sample Index: {sample_index}")
print(f"   Model Predicted: {prediction[0]}")
print(f"      Actual Label: {sample_true_label}")
print(f"        Confidence: {confidence:.2f}%")

if prediction[0] == sample_true_label:
    print("\nResult: Prediction was CORRECT.")
else:
    print("\nResult: Prediction was INCORRECT.")