# SMS Spam Classifier

An end-to-end machine learning project that classifies SMS and email messages as Spam or Not Spam.

## Project Overview

This project builds a spam classifier using Natural Language Processing (NLP) techniques and Logistic Regression. The model is deployed as a web application using Streamlit.

## Features

- Data preprocessing and cleaning
- Text preprocessing with stemming and stopword removal
- TF-IDF vectorization
- Logistic Regression classification
- Interactive web interface

## Dataset

The project uses the SMS Spam Collection dataset containing 5,572 messages:
- Ham (not spam): 4,516 messages
- Spam: 653 messages

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download NLTK data:
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## Usage

1. Train the model:
```bash
python main.py
```

2. Run the web application:
```bash
streamlit run app.py
```

## Model Performance

- Accuracy: 96.23%
- Precision (Spam): 95%
- Recall (Spam): 77%

## Project Structure

```
spam_classifier/
├── app.py                  # Streamlit web application
├── data_preprocessing.py   # Data loading and cleaning
├── eda.py                  # Exploratory data analysis
├── text_preprocessing.py   # Text transformation functions
├── model_training.py       # Model training and evaluation
├── main.py                 # Main pipeline script
├── model.pkl              # Trained classifier
├── vectorizer.pkl          # TF-IDF vectorizer
├── spam.csv                # Dataset
└── requirements.txt        # Python dependencies
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit

## License

This project is for educational purposes.
