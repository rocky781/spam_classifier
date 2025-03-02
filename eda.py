"""
Exploratory Data Analysis Module for SMS Spam Classifier
Analyzes the dataset to understand patterns and distributions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk


def download_nltk_data():
    """Download required NLTK data packages"""
    nltk.download('punkt')
    nltk.download('stopwords')


def add_text_features(df):
    """
    Add features based on text characteristics
    
    Args:
        df: DataFrame with 'text' column
        
    Returns:
        DataFrame with additional feature columns
    """
    df = df.copy()
    
    # Number of characters in the message
    df['num_characters'] = df['text'].apply(len)
    
    # Number of words in the message
    df['num_words'] = df['text'].apply(lambda x: len(nltk.word_tokenize(x)))
    
    # Number of sentences in the message
    df['num_sentences'] = df['text'].apply(lambda x: len(nltk.sent_tokenize(x)))
    
    return df


def get_label_distribution(df):
    """
    Get distribution of ham vs spam messages
    
    Args:
        df: DataFrame with 'target' column
        
    Returns:
        Series with value counts
    """
    return df['target'].value_counts()


def get_statistics(df):
    """
    Get descriptive statistics for the dataset
    
    Args:
        df: DataFrame with text features
        
    Returns:
        DataFrame with statistics
    """
    return df[['num_characters', 'num_words', 'num_sentences']].describe()


def get_ham_statistics(df):
    """
    Get statistics for ham messages only
    
    Args:
        df: DataFrame with text features
        
    Returns:
        DataFrame with statistics for ham messages
    """
    return df[df['target'] == 0][['num_characters', 'num_words', 'num_sentences']].describe()


def get_spam_statistics(df):
    """
    Get statistics for spam messages only
    
    Args:
        df: DataFrame with text features
        
    Returns:
        DataFrame with statistics for spam messages
    """
    return df[df['target'] == 1][['num_characters', 'num_words', 'num_sentences']].describe()


def plot_label_distribution(df, save_path=None):
    """
    Create pie chart showing ham vs spam distribution
    
    Args:
        df: DataFrame with 'target' column
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(8, 6))
    plt.pie(df['target'].value_counts(), labels=['ham', 'spam'], 
             autopct="%0.2f", colors=['skyblue', 'salmon'])
    plt.title('Distribution of Ham vs Spam Messages')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def plot_character_distribution(df, save_path=None):
    """
    Plot histogram of character counts for ham and spam
    
    Args:
        df: DataFrame with 'num_characters' and 'target' columns
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(12, 6))
    sns.histplot(df[df['target'] == 0]['num_characters'], label='ham', color='blue')
    sns.histplot(df[df['target'] == 1]['num_characters'], label='spam', color='red')
    plt.title('Distribution of Message Characters')
    plt.xlabel('Number of Characters')
    plt.ylabel('Count')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def plot_word_distribution(df, save_path=None):
    """
    Plot histogram of word counts for ham and spam
    
    Args:
        df: DataFrame with 'num_words' and 'target' columns
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(12, 6))
    sns.histplot(df[df['target'] == 0]['num_words'], label='ham', color='blue')
    sns.histplot(df[df['target'] == 1]['num_words'], label='spam', color='red')
    plt.title('Distribution of Message Words')
    plt.xlabel('Number of Words')
    plt.ylabel('Count')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def plot_pairplot(df, save_path=None):
    """
    Create pairplot to show relationships between features
    
    Args:
        df: DataFrame with text features and target
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(10, 8))
    sns.pairplot(df, hue='target', palette=['blue', 'red'])
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def perform_eda(df, output_dir=None):
    """
    Perform complete exploratory data analysis
    
    Args:
        df: DataFrame to analyze
        output_dir: Optional directory to save plots
    """
    # Add text features
    df = add_text_features(df)
    
    print("=" * 50)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 50)
    
    # Label distribution
    print("\n1. Label Distribution:")
    print(get_label_distribution(df))
    
    # Statistics
    print("\n2. Overall Statistics:")
    print(get_statistics(df))
    
    print("\n3. Ham Statistics:")
    print(get_ham_statistics(df))
    
    print("\n4. Spam Statistics:")
    print(get_spam_statistics(df))
    
    # Key observations
    ham_stats = get_ham_statistics(df)
    spam_stats = get_spam_statistics(df)
    
    print("\n5. Key Observations:")
    print(f"   - Average chars in ham: {ham_stats.loc['mean', 'num_characters']:.2f}")
    print(f"   - Average chars in spam: {spam_stats.loc['mean', 'num_characters']:.2f}")
    print(f"   - Average words in ham: {ham_stats.loc['mean', 'num_words']:.2f}")
    print(f"   - Average words in spam: {spam_stats.loc['mean', 'num_words']:.2f}")
    
    # Create plots if output_dir is provided
    if output_dir:
        plot_label_distribution(df, f"{output_dir}/label_distribution.png")
        plot_character_distribution(df, f"{output_dir}/character_distribution.png")
        plot_word_distribution(df, f"{output_dir}/word_distribution.png")
        print(f"\nPlots saved to {output_dir}")
    
    return df


if __name__ == "__main__":
    from data_preprocessing import preprocess_data
    
    # Download NLTK data
    download_nltk_data()
    
    # Load and preprocess data
    df = preprocess_data('spam.csv')
    
    # Perform EDA
    df = perform_eda(df)
