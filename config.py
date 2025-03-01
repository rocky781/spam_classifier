"""
Configuration settings for SMS Spam Classifier
Centralized configuration for easy modification
"""

# Data configuration
DATA_CONFIG = {
    'file_path': 'spam.csv',
    'encoding': 'latin-1',
    'test_size': 0.2,
    'random_state': 42
}

# Model configuration
MODEL_CONFIG = {
    'vectorizer_max_features': 5000,
    'model_type': 'LogisticRegression',
    'model_params': {
        'max_iter': 1000
    }
}

# Text preprocessing configuration
PREPROCESSING_CONFIG = {
    'lowercase': True,
    'remove_stopwords': True,
    'remove_punctuation': True,
    'stemming': True,
    'stemmer_type': 'porter'
}

# Application configuration
APP_CONFIG = {
    'title': 'SMS/Email Spam Classifier',
    'page_icon': '',
    'layout': 'centered',
    'input_height': 150
}

# Paths
PATHS = {
    'model': 'model.pkl',
    'vectorizer': 'vectorizer.pkl',
    'data': 'spam.csv'
}
