import zipfile
import os

# Unzip the dataset
zip_file_path = 'BU4DFE_BND_V1.1.zip'
extract_path = 'extracted_files'

with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Files extracted successfully.")
