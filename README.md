# 3D Facial Expression Recognition

What if a computer could understand emotions just by looking at a face? This project is an end-to-end journey that starts with over 60,000 raw 3D data files and ends with a "smart" application that can recognize six different human emotions with **99.98% accuracy**.

This project uses the **BU-4DFE** dataset and a **Random Forest** machine learning model to classify expressions.

## 📱 The Final Application

Here is the final result: an interactive app where you can test the trained model. You can select any emotion, and the app will pull a random "unseen" sample from our test data, feed it to the model, and show you if the prediction was correct.

![Facial Expression Tester GUI](Images/gui_screenshot.png)  

## 📊 The Proof: It Works!

The final model was trained on 70% of the data and then "quizzed" on the 30% it had never seen before. The results were outstanding.

* **Overall Accuracy:** **99.98%**
* **Performance by Emotion:** It learned to identify every single expression with near-perfect precision.

**Classification Report (Test Data):**
```
              precision    recall  f1-score   support

       Angry       1.00      1.00      1.00      3037
      Disgust       1.00      1.00      1.00      3051
         Fear       1.00      1.00      1.00      3013
        Happy       1.00      1.00      1.00      2992
          Sad       1.00      1.00      1.00      3043
     Surprise       1.00      1.00      1.00      2985

     accuracy                           1.00     18121
```

## 🧠 The Journey: How This Was Built

This project was built in four main phases, turning a mountain of messy data into a smart, working application.

### Phase 1: The Digital Librarian (`run.py`)

* **The Problem:** The project started with over 60,000 `.bnd` files. Each file was a "snapshot" of a face, but they were all scattered in a deep, messy folder structure like `Subject/Expression/Frame.bnd`.
* **The Solution:** The `run.py` script acts like a librarian. It crawls through every single folder, reads the folder names to get the correct "Angry" or "Happy" label, and then opens the file to read the 83 3D (X,Y,Z) coordinates. It organizes all 60,000+ snapshots into a single, clean "book" (a data file called `landmarks_dataset.pkl`).

### Phase 2: The Translator (`extract_features.py`)

* **The Problem:** A computer can't "see" 83 3D dots. It just understands rows of numbers. A list of 83 coordinates `[ [x,y,z], [x,y,z], ... ]` is meaningless to it.
* **The Solution:** The `extract_features.py` script acts as a translator. It takes the 83 coordinates for each snapshot and "flattens" them into a single, long row of 249 numbers (`83 x 3 = 249`). This "feature vector" is a unique numerical signature that the computer *can* read and learn from.

### Phase 3: The Teacher (`train_model.py`)

* **The Problem:** Now we have 60,000 "signatures," but how does the computer know which one means "Angry" and which one means "Happy"?
* **The Solution:** We train it! The `train_model.py` script is the "teacher."
    1.  First, we give it a "final exam." We split the data, hiding 30% of it (`X_test`). The model *never* gets to see this data while learning.
    2.  Next, we "teach" a **Random Forest** (a committee of 100 smart "decision trees") using the other 70% of the data. The model learns the patterns that connect a 249-number signature to a specific emotion.
    3.  Finally, we "grade" the model using the 30% "final exam" data it's never seen. The 99.98% score proves it really *learned* the patterns and didn't just memorize the answers.
    4.  The final, trained "brain" is saved to `random_forest_model.joblib`.

### Phase 4: The Showcase (`gui_test_expressions.py`)

* **The Problem:** The "brain" is saved in a file, but we need a way to interact with it.
* **The Solution:** This script uses **Tkinter** to build a simple user interface. It loads the `random_forest_model.joblib` "brain" and lets you test it. When you click "Test Angry," it feeds the model a random "Angry" snapshot from the "final exam" data and instantly shows you what the model *thinks* it is.

## 🛠️ How to Run This Project

### 1. Requirements
You'll need Python and a few key libraries.
```bash
pip install pandas numpy scikit-learn
```

### 2. Get the Data
This project relies on the **BU-4DFE dataset**, which is too large to include on GitHub. To run this project yourself, you must download the dataset and place it in the following folder structure:
`/project-bala/extracted_files/BU4DFE_BND_V1.1/`

### 3. Run the Full Pipeline (Step-by-Step)
You must run these scripts in order from your terminal.

1.  **Extract the Data:** (This will take a few minutes)
    ```bash
    python run.py
    ```
2.  **Translate the Data:** (This is very fast)
    ```bash
    python extract_features.py
    ```
3.  **Train the Model:** (This may take a minute or two)
    ```bash
    python train_model.py
    ```

### 4. Launch the App!
After the first three steps are complete, you can run the final application anytime.
```bash
python gui_test_expressions.py
```

## 📁 Project Files

* `run.py`: **(Phase 1)** Reads all 60,000+ files and creates the first dataset.
* `extract_features.py`: **(Phase 2)** Translates 3D coordinates into 1D feature vectors.
* `train_model.py`: **(Phase 3)** Trains the model and saves the "brain" (`.joblib` file).
* `gui_test_expressions.py`: **(Phase 4)** The final, runnable GUI application.
* `predict.py`: A simple test script for one-off predictions in the terminal.
* `.gitignore`: Tells Git to ignore the large data files and Python cache.
* `README.md`: This file!
