"""
Model Training Module for SMS Spam Classifier
Handles TF-IDF vectorization and model training
"""

import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def split_data(df, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        df: DataFrame with 'text' and 'target' columns
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df['text']
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def create_vectorizer():
    """
    Create and configure TF-IDF vectorizer
    
    Returns:
        Configured TfidfVectorizer
    """
    vectorizer = TfidfVectorizer(max_features=5000)
    return vectorizer


def train_model(X_train, y_train):
    """
    Train a Logistic Regression classifier
    
    Args:
        X_train: Training text data
        y_train: Training labels
        
    Returns:
        Trained model
    """
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test text data
        y_test: Test labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    results = {
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix,
        'classification_report': class_report
    }
    
    return results


def print_evaluation_results(results):
    """
    Print evaluation results in a formatted way
    
    Args:
        results: Dictionary with evaluation metrics
    """
    print("=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"\nAccuracy: {results['accuracy']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])
    print(f"\nClassification Report:")
    print(results['classification_report'])


def save_model(model, vectorizer, model_path='model.pkl', vectorizer_path='vectorizer.pkl'):
    """
    Save trained model and vectorizer to disk
    
    Args:
        model: Trained model
        vectorizer: Fitted vectorizer
        model_path: Path to save model
        vectorizer_path: Path to save vectorizer
    """
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"Model saved to {model_path}")
    print(f"Vectorizer saved to {vectorizer_path}")


def load_model(model_path='model.pkl', vectorizer_path='vectorizer.pkl'):
    """
    Load trained model and vectorizer from disk
    
    Args:
        model_path: Path to model file
        vectorizer_path: Path to vectorizer file
        
    Returns:
        model, vectorizer
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    
    return model, vectorizer


def train_and_evaluate(df):
    """
    Complete training and evaluation pipeline
    
    Args:
        df: Preprocessed DataFrame with 'text' and 'target'
        
    Returns:
        Trained model, vectorizer, and evaluation results
    """
    print("=" * 50)
    print("TRAINING SPAM CLASSIFIER MODEL")
    print("=" * 50)
    
    # Split data
    print("\n1. Splitting data...")
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Create and fit vectorizer
    print("\n2. Creating TF-IDF vectorizer...")
    vectorizer = create_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Train model
    print("\n3. Training Logistic Regression model...")
    model = train_model(X_train_tfidf, y_train)
    
    # Evaluate model
    print("\n4. Evaluating model...")
    results = evaluate_model(model, X_test_tfidf, y_test)
    print_evaluation_results(results)
    
    return model, vectorizer, results


if __name__ == "__main__":
    from data_preprocessing import preprocess_data
    from text_preprocessing import preprocess_dataset
    
    # Load and preprocess data
    print("Loading data...")
    df = preprocess_data('spam.csv')
    
    # Apply text preprocessing
    print("Preprocessing text...")
    df = preprocess_dataset(df)
    
    # Train and evaluate
    model, vectorizer, results = train_and_evaluate(df)
    
    # Save model
    save_model(model, vectorizer)
