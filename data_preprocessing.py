"""
Data Preprocessing Module for SMS Spam Classifier
Handles loading and cleaning the SMS dataset
"""

import pandas as pd
import numpy as np


def load_data(file_path):
    """
    Load the SMS spam dataset from CSV file
    
    Args:
        file_path: Path to the spam.csv file
        
    Returns:
        DataFrame with the loaded data
    """
    df = pd.read_csv(file_path, encoding='latin-1')
    return df


def clean_data(df):
    """
    Clean the dataset by removing unnecessary columns
    and renaming columns for clarity
    
    Args:
        df: Raw DataFrame loaded from CSV
        
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    # Drop unnecessary columns that are mostly empty
    df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace=True)
    
    # Rename columns to more descriptive names
    df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)
    
    return df


def encode_labels(df):
    """
    Convert ham/spam labels to numerical values
    ham = 0 (not spam), spam = 1
    
    Args:
        df: DataFrame with 'target' column containing 'ham' or 'spam'
        
    Returns:
        DataFrame with encoded labels
    """
    from sklearn.preprocessing import LabelEncoder
    
    df = df.copy()
    encoder = LabelEncoder()
    df['target'] = encoder.fit_transform(df['target'])
    
    return df


def remove_duplicates(df):
    """
    Remove duplicate entries from the dataset
    
    Args:
        df: DataFrame to remove duplicates from
        
    Returns:
        DataFrame with duplicates removed
    """
    df = df.copy()
    df = df.drop_duplicates(keep='first')
    return df


def preprocess_data(file_path):
    """
    Full preprocessing pipeline for the spam dataset
    
    Args:
        file_path: Path to the spam.csv file
        
    Returns:
        Preprocessed DataFrame ready for analysis
    """
    # Load data
    df = load_data(file_path)
    
    # Clean data
    df = clean_data(df)
    
    # Encode labels
    df = encode_labels(df)
    
    # Remove duplicates
    df = remove_duplicates(df)
    
    return df


if __name__ == "__main__":
    # Test the preprocessing
    df = preprocess_data('spam.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nLabel distribution:")
    print(df['target'].value_counts())
