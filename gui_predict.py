import tkinter as tk
from tkinter import font
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import random

# --- 1. Load Model and Data (Do this ONCE at the start) ---
print("Loading model and data... This may take a second.")
try:
    # Load the trained model
    MODEL = joblib.load('random_forest_model.joblib')
    
    # Load the dataset to get our test samples
    df = pd.read_pickle('features_dataset.pkl')
    
    # Prepare X and y just like in train_model.py
    X = np.vstack(df['features'].values)
    y = df['expression']
    
    # Split the data with the *exact same* settings to get our test set
    X_train, X_TEST, y_train, Y_TEST = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Reset index so we can pick by random integer
    Y_TEST = Y_TEST.reset_index(drop=True)
    
    print("Model and data loaded successfully.")
    
except FileNotFoundError:
    print("Error: Could not find model or data files.")
    print("Make sure 'random_forest_model.joblib' and 'features_dataset.pkl' are in the same folder.")
    MODEL = None

# --- 2. Define the Prediction Function ---
def get_new_prediction():
    if MODEL is None:
        lbl_prediction.config(text="Error: Model not loaded")
        return

    # Pick a random sample from our test set
    sample_index = random.randint(0, len(X_TEST) - 1)
    
    sample_features = X_TEST[sample_index]
    sample_true_label = Y_TEST.iloc[sample_index]
    
    # Reshape for the model (it expects a 2D array)
    sample_features_reshaped = sample_features.reshape(1, -1)
    
    # Make the prediction
    prediction = MODEL.predict(sample_features_reshaped)[0]
    
    # --- 3. Update the GUI Labels ---
    lbl_prediction.config(text=f"Prediction: {prediction}")
    lbl_actual.config(text=f"Actual: {sample_true_label}")
    
    # Change color based on result
    if prediction == sample_true_label:
        lbl_result.config(text="Result: CORRECT", fg="green")
    else:
        lbl_result.config(text="Result: INCORRECT", fg="red")

# --- 4. Create the GUI Window ---
window = tk.Tk()
window.title("Facial Expression Recognizer")
window.geometry("400x300")
window.config(padx=20, pady=20)

# Define fonts
title_font = font.Font(family="Arial", size=16, weight="bold")
label_font = font.Font(family="Arial", size=14)
result_font = font.Font(family="Arial", size=14, weight="bold")

# Create the widgets
lbl_title = tk.Label(window, text="Expression Predictor", font=title_font)
lbl_title.pack(pady=10)

btn_predict = tk.Button(
    window,
    text="Get Random Prediction",
    font=label_font,
    command=get_new_prediction,
    bg="#4CAF50",
    fg="white",
    width=25,
    height=2
)
btn_predict.pack(pady=20)

lbl_prediction = tk.Label(window, text="Prediction: ---", font=label_font)
lbl_prediction.pack(pady=5)

lbl_actual = tk.Label(window, text="Actual: ---", font=label_font)
lbl_actual.pack(pady=5)

lbl_result = tk.Label(window, text="Result: ---", font=result_font)
lbl_result.pack(pady=10)

# --- 5. Run the Application ---
window.mainloop()