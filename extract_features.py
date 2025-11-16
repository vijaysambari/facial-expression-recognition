import pandas as pd
import numpy as np

# Load saved data
df = pd.read_pickle('landmarks_dataset.pkl')

# Feature extraction: flatten all landmark coordinates
def flatten_landmarks(landmarks):
    return np.array(landmarks).flatten()

# Apply the function to the landmarks column
df['features'] = df['landmarks'].apply(flatten_landmarks)

# Drop the original 'landmarks' column if not needed
df = df.drop(columns=['landmarks'])

# Save the feature-extracted DataFrame
df.to_pickle('features_dataset.pkl')

print("Feature extraction complete.")
print("Shape:", df.shape)
print(df.head())
