import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- 1. Load Data ---
print("Loading features_dataset.pkl...")
try:
    df = pd.read_pickle('features_dataset.pkl')
except FileNotFoundError:
    print("Error: features_dataset.pkl not found.")
    print("Please run extract_features.py first.")
    exit()

print(f"Data loaded. Shape: {df.shape}")

# --- 2. Prepare Data for Scikit-learn ---

# 'X' (features) is the 'features' column.
# We need to stack the arrays into a 2D numpy array for the model.
X = np.vstack(df['features'].values)

# 'y' (labels) is the 'expression' column
y = df['expression']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,    # Use 30% of data for testing
    random_state=42,  # Ensures reproducible results
    stratify=y        # Ensures balanced classes in train/test splits
)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# --- 3. Train Random Forest Classifier ---
print("\nTraining Random Forest model...")
# Initialize the classifier
# n_estimators=100 means 100 trees in the forest.
# n_jobs=-1 uses all available CPU cores for training.
rf_classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_classifier.fit(X_train, y_train)
print("Model training complete.")

# --- 4. Evaluate the Model ---
print("\n--- Model Evaluation ---")
# Make predictions on the test data
y_pred = rf_classifier.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Print detailed classification report (includes F1-score)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Optional: Print confusion matrix
# print("\nConfusion Matrix:")
# print(confusion_matrix(y_test, y_pred))

# --- 5. Save the Trained Model ---
model_filename = 'random_forest_model.joblib'
joblib.dump(rf_classifier, model_filename)
print(f"\nTrained model saved as: {model_filename}")