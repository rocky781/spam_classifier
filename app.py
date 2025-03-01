"""
Streamlit Web Application for SMS Spam Classifier
Provides a user-friendly interface to classify messages
"""

import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer


# Initialize stemmer
ps = PorterStemmer()


def transform_text(text):
    """
    Transform text for prediction
    
    Args:
        text: Input message text
        
    Returns:
        Transformed text ready for prediction
    """
    # Convert to lowercase
    text = text.lower()
    
    # Tokenize
    text = nltk.word_tokenize(text)
    
    # Remove non-alphanumeric
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Remove stopwords and punctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Stem words
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)


def load_models():
    """
    Load trained model and vectorizer
    
    Returns:
        tuple: (vectorizer, model)
    """
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return vectorizer, model


def main():
    """
    Main Streamlit application
    """
    # Set page title
    st.set_page_config(
        page_title="SMS Spam Classifier",
        page_icon="",
        layout="centered"
    )
    
    # App header
    st.title("SMS/Email Spam Classifier")
    st.markdown("---")
    
    # Description
    st.markdown("""
    This app classifies SMS or email messages as **Spam** or **Not Spam** 
    using a Machine Learning model trained on thousands of messages.
    """)
    
    st.markdown("---")
    
    # Input text area
    input_sms = st.text_area(
        "Enter the message you want to classify:",
        height=150,
        placeholder="Type your message here..."
    )
    
    # Predict button
    if st.button("Classify Message", type="primary"):
        if input_sms.strip():
            # Load models
            vectorizer, model = load_models()
            
            # Transform input
            transformed_sms = transform_text(input_sms)
            
            # Vectorize
            vector_input = vectorizer.transform([transformed_sms])
            
            # Predict
            result = model.predict(vector_input)[0]
            
            # Display result
            st.markdown("---")
            if result == 1:
                st.error("This message is **SPAM**")
                st.warning("Be cautious! This message appears to be unsolicited or malicious.")
            else:
                st.success("This message is **NOT SPAM**")
                st.info("This message appears to be legitimate.")
        else:
            st.warning("Please enter a message to classify.")
    
    # Information section
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown("""
    1. **Text Preprocessing**: The message is cleaned and transformed
    2. **Vectorization**: Text is converted to numerical features using TF-IDF
    3. **Prediction**: A Logistic Regression model classifies the message
    
    The model was trained on thousands of labeled SMS messages and achieves
    high accuracy in distinguishing between spam and legitimate messages.
    """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>SMS Spam Classifier - ML Project</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
