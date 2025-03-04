"""
Prediction script for SMS Spam Classifier
Allows making predictions on new messages
"""

import pickle
from text_preprocessing import transform_text


def load_models():
    """
    Load trained model and vectorizer
    
    Returns:
        tuple: (vectorizer, model)
    """
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return vectorizer, model


def predict_spam(message):
    """
    Predict if a message is spam or not
    
    Args:
        message: Text message to classify
        
    Returns:
        str: "Spam" or "Not Spam"
    """
    # Load models
    vectorizer, model = load_models()
    
    # Transform message
    transformed = transform_text(message)
    
    # Vectorize
    vector_input = vectorizer.transform([transformed])
    
    # Predict
    result = model.predict(vector_input)[0]
    
    return "Spam" if result == 1 else "Not Spam"


def main():
    """
    Interactive prediction interface
    """
    print("=" * 50)
    print("SMS SPAM CLASSIFIER - PREDICTION")
    print("=" * 50)
    print("\nEnter messages to classify (type 'quit' to exit)")
    print("-" * 50)
    
    while True:
        message = input("\nEnter message: ")
        
        if message.lower() == 'quit':
            print("Goodbye!")
            break
        
        if not message.strip():
            print("Please enter a message")
            continue
        
        result = predict_spam(message)
        
        if result == "Spam":
            print(f"Result: SPAM")
        else:
            print(f"Result: NOT SPAM")


if __name__ == "__main__":
    main()
