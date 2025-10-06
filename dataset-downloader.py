# This script is used to download the dataset using kagglehub
# You must run this script once before start working on the data

import kagglehub
import os
import shutil

path = kagglehub.dataset_download("oscarbatiz/los-angeles-airbnb-listings")

print(f"Dataset downloaded in cache! Copying into the project folder...\nCache path: {path}")

if not os.path.exists("./datasets"):
    os.mkdir("./datasets")

shutil.copy2(f"{path}/listings.csv", "./datasets/listings.csv")

print("Dataset downloaded successfully!")
