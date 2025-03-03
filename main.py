"""
Main script to run the complete SMS Spam Classification pipeline
"""

from data_preprocessing import preprocess_data
from text_preprocessing import preprocess_dataset
from model_training import train_and_evaluate, save_model


def main():
    """
    Execute the complete spam classification pipeline
    """
    print("=" * 60)
    print("SMS SPAM CLASSIFIER - COMPLETE PIPELINE")
    print("=" * 60)
    
    # Step 1: Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")
    df = preprocess_data('spam.csv')
    print(f"Loaded {len(df)} messages after cleaning")
    print(f"Spam: {df['target'].sum()}, Ham: {len(df) - df['target'].sum()}")
    
    # Step 2: Apply text preprocessing
    print("\n[Step 2] Applying text preprocessing...")
    df = preprocess_dataset(df)
    print("Text preprocessing complete")
    
    # Step 3: Train and evaluate model
    print("\n[Step 3] Training and evaluating model...")
    model, vectorizer, results = train_and_evaluate(df)
    
    # Step 4: Save model
    print("\n[Step 4] Saving model...")
    save_model(model, vectorizer)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nYou can now use the model for prediction!")
    print("Run: streamlit run app.py")


if __name__ == "__main__":
    main()
