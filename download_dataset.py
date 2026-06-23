import os
import shutil
import kagglehub

def download_and_setup():
    print("Starting download of FIFA World Cup 2026 Player Performance Dataset from Kaggle...")
    
    # Download latest version of the dataset
    try:
        download_path = kagglehub.dataset_download("rauffauzanrambe/fifa-world-cup-2026-player-performance-dataset")
        print(f"Dataset downloaded successfully to cache: {download_path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    # List all files in the downloaded dataset folder
    files = os.listdir(download_path)
    print(f"Files found in the downloaded folder: {files}")

    csv_files = [f for f in files if f.endswith('.csv')]
    if not csv_files:
        print("No CSV files found in the downloaded dataset!")
        return

    print(f"Found CSV files: {csv_files}")
    
    # We will copy the first CSV file found and rename it to 'raw_fifa_data.csv' in our workspace
    source_csv = os.path.join(download_path, csv_files[0])
    destination_csv = os.path.join(os.getcwd(), "raw_fifa_data.csv")
    
    try:
        shutil.copy(source_csv, destination_csv)
        print(f"Copied dataset to workspace: {destination_csv}")
        print("Dataset setup is complete!")
    except Exception as e:
        print(f"Failed to copy file to workspace: {e}")

if __name__ == "__main__":
    download_and_setup()
