# download dataset
import kagglehub
path = kagglehub.dataset_download("nunenuh/pytorch-challange-flower-dataset")

# move it to .data folder
import os
import shutil
os.makedirs("data", exist_ok=True)
path = shutil.move(path, "data/pytorch-challange-flower-dataset")
print("Path to dataset files:", path)