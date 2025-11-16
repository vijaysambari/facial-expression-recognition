import pandas as pd
import glob
import os

def read_bnd_file(filepath):
    landmarks = []
    with open(filepath, 'r') as file:
        for line in file:
            line = line.strip()
            parts = line.split()
            if len(parts) == 4:
                try:
                    # parts[0] is landmark index (ignored)
                    x, y, z = map(float, parts[1:])  # Correctly extract X,Y,Z
                    landmarks.append([x, y, z])
                except ValueError:
                    continue  # skip lines with unexpected data
    return landmarks

def load_bnd_dataset(directory):
    dataset = []
    bnd_files = glob.glob(os.path.join(directory, '**', '*.bnd'), recursive=True)

    total_files = len(bnd_files)
    print(f"Found {total_files} files. Starting extraction...")

    for i, filepath in enumerate(bnd_files):
        parts = filepath.replace("\\", "/").split('/')
        subject = parts[-3]
        expression = parts[-2]
        frame = parts[-1].split('.')[0]

        landmarks = read_bnd_file(filepath)

        dataset.append({
            'subject': subject,
            'expression': expression,
            'frame': int(frame),
            'landmarks': landmarks
        })

        if (i+1) % 500 == 0 or (i+1) == total_files:
            print(f"Processed {i+1}/{total_files} files.")

    return pd.DataFrame(dataset)

# Run the dataset loading
data_dir = os.path.join(os.getcwd(), 'extracted_files', 'BU4DFE_BND_V1.1')


landmark_df = load_bnd_dataset(data_dir)

# Verify loaded DataFrame
print("DataFrame loaded with shape:", landmark_df.shape)
print(landmark_df.head(500))
# The .head() function only shows the first 5 rows by default.

landmark_df.to_pickle('landmarks_dataset.pkl')
print("DataFrame saved as landmarks_dataset.pkl")

