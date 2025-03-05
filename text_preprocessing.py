"""
Text Preprocessing Module for SMS Spam Classifier
Handles text cleaning and transformation for ML model input
"""

import string
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords


# Initialize stemmer
ps = PorterStemmer()


def lowercase_text(text):
    """
    Convert text to lowercase
    
    Args:
        text: Input text string
        
    Returns:
        Lowercase text
    """
    return text.lower()


def tokenize_text(text):
    """
    Tokenize text into words
    
    Args:
        text: Input text string
        
    Returns:
        List of tokens
    """
    return nltk.word_tokenize(text)


def remove_non_alphanumeric(tokens):
    """
    Remove non-alphanumeric tokens
    
    Args:
        tokens: List of word tokens
        
    Returns:
        List of alphanumeric tokens
    """
    return [token for token in tokens if token.isalnum()]


def remove_stopwords(tokens):
    """
    Remove common English stopwords
    
    Args:
        tokens: List of word tokens
        
    Returns:
        List of tokens with stopwords removed
    """
    stop_words = set(stopwords.words('english'))
    return [token for token in tokens if token not in stop_words]


def remove_punctuation(tokens):
    """
    Remove punctuation marks
    
    Args:
        tokens: List of word tokens
        
    Returns:
        List of tokens without punctuation
    """
    return [token for token in tokens if token not in string.punctuation]


def stem_words(tokens):
    """
    Apply Porter stemming to words
    
    Args:
        tokens: List of word tokens
        
    Returns:
        List of stemmed tokens
    """
    return [ps.stem(token) for token in tokens]


def transform_text(text):
    """
    Complete text transformation pipeline
    
    Steps:
    1. Convert to lowercase
    2. Tokenize
    3. Remove non-alphanumeric
    4. Remove stopwords
    5. Remove punctuation
    6. Stem words
    
    Args:
        text: Input text string
        
    Returns:
        Transformed text string
    """
    # Lowercase
    text = lowercase_text(text)
    
    # Tokenize
    text = tokenize_text(text)
    
    # Remove non-alphanumeric
    text = remove_non_alphanumeric(text)
    
    # Remove stopwords and punctuation
    y = []
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Stem words
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)


def preprocess_dataset(df, text_column='text'):
    """
    Apply text transformation to entire dataset
    
    Args:
        df: DataFrame with text column
        text_column: Name of the column containing text
        
    Returns:
        DataFrame with preprocessed text
    """
    df = df.copy()
    df[text_column] = df[text_column].apply(transform_text)
    return df


if __name__ == "__main__":
    # Test the transformation
    test_messages = [
        "Hey! Are you coming to the party tonight?",
        "FREE URGENT! You have won a $1000 cash prize! Call now!",
        "I'll call you later. Thanks!"
    ]
    
    print("Text Preprocessing Test")
    print("=" * 50)
    
    for msg in test_messages:
        print(f"\nOriginal: {msg}")
        print(f"Transformed: {transform_text(msg)}")
