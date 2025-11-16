import tkinter as tk
from tkinter import font
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import random

# --- 1. Load Model and Data (Do this ONCE at the start) ---
print("Loading model and data... This may take a second.")

# Define the expressions we are looking for
EXPRESSIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise"]
MODEL = None
TEST_DATA = {} # We'll store our test data in a dictionary

try:
    # Load the trained model
    MODEL = joblib.load('random_forest_model.joblib')
    
    # Load the dataset
    df = pd.read_pickle('features_dataset.pkl')
    
    # Prepare X and y
    X = np.vstack(df['features'].values)
    y = df['expression']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # --- FIXED: Pre-sort the test data by expression ---
    print("Sorting test data by expression...")

    # This is the fix: Convert y_test to a plain Numpy array.
    # This discards the original Pandas indices and creates a new
    # array with indices 0-18120, matching X_test perfectly.
    y_test_numpy = np.array(y_test)

    for exp in EXPRESSIONS:
        # Use np.where to find the *Numpy indices* where the expression matches
        numpy_indices = np.where(y_test_numpy == exp)[0]
        
        # Store the relevant feature data
        TEST_DATA[exp] = {
            'X': X_test[numpy_indices],       # This now works!
            'y': y_test_numpy[numpy_indices]  # This also works!
        }
    
    print("Model and data loaded successfully.")

except FileNotFoundError:
    print("Error: Could not find model or data files.")
    # We will check for MODEL = None in the function

# --- 2. Define the Prediction Function ---
def test_specific_expression(expression):
    if MODEL is None:
        lbl_prediction.config(text="Error: Model not loaded")
        return

    # 1. Get the pre-sorted data for the chosen expression
    expression_data = TEST_DATA[expression]
    
    # 2. Pick a random sample *from that specific list*
    try:
        sample_index = random.randint(0, len(expression_data['X']) - 1)
    except ValueError:
        # This happens if there are no test samples for this expression
        lbl_prediction.config(text=f"No test data for {expression}")
        lbl_actual.config(text="Testing: ---")
        lbl_result.config(text="Result: ---", fg="black")
        return

    sample_features = expression_data['X'][sample_index]
    sample_true_label = expression_data['y'][sample_index] # This will *always* be the expression we clicked
    
    # 3. Reshape and predict
    sample_features_reshaped = sample_features.reshape(1, -1)
    prediction = MODEL.predict(sample_features_reshaped)[0]
    
    # 4. Update the GUI Labels
    lbl_prediction.config(text=f"Prediction: {prediction}")
    lbl_actual.config(text=f"Testing: {sample_true_label}")
    
    # 5. Change color based on result
    if prediction == sample_true_label:
        lbl_result.config(text="Result: CORRECT", fg="green")
    else:
        lbl_result.config(text="Result: INCORRECT", fg="red")

# --- 3. Create the GUI Window ---
window = tk.Tk()
window.title("Facial Expression Tester")
window.geometry("500x450")
window.config(padx=20, pady=20)

# Define fonts
title_font = font.Font(family="Arial", size=16, weight="bold")
label_font = font.Font(family="Arial", size=14)
result_font = font.Font(family="Arial", size=14, weight="bold")

# Title
lbl_title = tk.Label(window, text="Expression Tester", font=title_font)
lbl_title.pack(pady=10)

# --- Create a frame for the buttons ---
button_frame = tk.Frame(window)
button_frame.pack(pady=10)

# Create the 6 buttons
# We use a 'lambda' to pass the expression name to our function
btn_angry = tk.Button(button_frame, text="Test Angry", command=lambda: test_specific_expression("Angry"), width=15)
btn_angry.grid(row=0, column=0, padx=5, pady=5)

btn_disgust = tk.Button(button_frame, text="Test Disgust", command=lambda: test_specific_expression("Disgust"), width=15)
btn_disgust.grid(row=0, column=1, padx=5, pady=5)

btn_fear = tk.Button(button_frame, text="Test Fear", command=lambda: test_specific_expression("Fear"), width=15)
btn_fear.grid(row=1, column=0, padx=5, pady=5)

btn_happy = tk.Button(button_frame, text="Test Happy", command=lambda: test_specific_expression("Happy"), width=15)
btn_happy.grid(row=1, column=1, padx=5, pady=5)

btn_sad = tk.Button(button_frame, text="Test Sad", command=lambda: test_specific_expression("Sad"), width=15)
btn_sad.grid(row=2, column=0, padx=5, pady=5)

btn_surprise = tk.Button(button_frame, text="Test Surprise", command=lambda: test_specific_expression("Surprise"), width=15)
btn_surprise.grid(row=2, column=1, padx=5, pady=5)


# --- Create the result labels ---
result_frame = tk.Frame(window)
result_frame.pack(pady=20)

lbl_actual = tk.Label(result_frame, text="Testing: ---", font=label_font)
lbl_actual.pack(pady=5)

lbl_prediction = tk.Label(result_frame, text="Prediction: ---", font=label_font)
lbl_prediction.pack(pady=5)

lbl_result = tk.Label(result_frame, text="Result: ---", font=result_font)
lbl_result.pack(pady=10)

# --- 4. Run the Application ---
window.mainloop()