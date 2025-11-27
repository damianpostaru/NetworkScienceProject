"""
Script to download and import the Ultimate UFC Dataset from Kaggle.
"""

import os
import kagglehub
import pandas as pd


def download_dataset():
    """Download the latest version of the Ultimate UFC Dataset from Kaggle."""
    path = kagglehub.dataset_download("mdabbert/ultimate-ufc-dataset", path='../data/raw')
    print("Path to dataset files:", path)
    return path


def load_dataset(path):
    """
    Load the UFC dataset into a pandas DataFrame.
    
    Args:
        path: Path to the directory containing the dataset files.
        
    Returns:
        A dictionary of DataFrames, one for each CSV file in the dataset.
        
    Raises:
        FileNotFoundError: If the dataset path does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    
    dataframes = {}
    
    # List all CSV files in the dataset directory
    for filename in os.listdir(path):
        if filename.endswith('.csv'):
            filepath = os.path.join(path, filename)
            # Use filename without extension as the key
            df_name = os.path.splitext(filename)[0]
            try:
                dataframes[df_name] = pd.read_csv(filepath)
                print(f"Loaded {filename}: {len(dataframes[df_name])} rows")
            except pd.errors.ParserError as e:
                print(f"Warning: Could not parse {filename}: {e}")
            except Exception as e:
                print(f"Warning: Error loading {filename}: {e}")
    
    return dataframes


def main():
    """Main function to download and load the UFC dataset."""
    # Download the dataset
    dataset_path = download_dataset()
    
    # Load all CSV files into DataFrames
    dataframes = load_dataset(dataset_path)
    
    # Display summary of loaded data
    print("\nDataset Summary:")
    print("-" * 40)
    for name, df in dataframes.items():
        print(f"{name}: {df.shape[0]} rows, {df.shape[1]} columns")
    
    return dataframes


if __name__ == "__main__":
    main()
