#!/bin/bash
# Setup script for SMS Spam Classifier

echo "Setting up SMS Spam Classifier..."

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    uv venv
fi

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
uv pip install -r requirements.txt

# Download NLTK data
echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# Train model if not exists
if [ ! -f "model.pkl" ]; then
    echo "Training model..."
    python main.py
fi

echo "Setup complete!"
echo ""
echo "To run the application:"
echo "  streamlit run app.py"
echo ""
echo "To make predictions:"
echo "  python predict.py"
