
import kagglehub

# Download dataset directly into your project folder
path = kagglehub.dataset_download(
    "salader/dogsvscats",
    output_dir="./dataset"
)

print("Dataset downloaded to:", path)
