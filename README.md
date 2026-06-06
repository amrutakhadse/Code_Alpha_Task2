# Task 2: Chatbot for FAQs

## Overview
This project implements an FAQ chatbot that uses Natural Language Processing (NLP) techniques to match user questions with the most relevant FAQ answers.

## Features
- **FAQ Collection**: Pre-defined FAQs stored in CSV format
- **Text Preprocessing**: Uses regex-based tokenization, stopword removal, and text cleaning
- **Question Matching**: Uses TF-IDF vectorization and cosine similarity to find the best matching FAQ
- **Chatbot Response**: Returns the most relevant answer based on similarity scores
- **Interactive CLI**: Simple command-line interface for user interaction
- **Web Interface**: Modern web-based chat UI with Flask

## Requirements
- Python 3.7+
- pandas
- scikit-learn
- flask (for web interface)

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Command-Line Interface (CLI)

Run the chatbot in your terminal:
```bash
python main.py
```

### Option 2: Web-Based Interface

Run the Flask web application:
```bash
python web_app.py
```

Then open your browser and navigate to: `http://localhost:5000`

The web interface provides a modern, interactive chat UI with real-time responses.

## How It Works

1. **Data Loading**: FAQs are loaded from `faq_data.csv`
2. **Preprocessing**: 
   - Text is converted to lowercase
   - Tokenization using regex (no external dependencies)
   - Stopword removal using built-in stopwords list
   - Punctuation removal
   - Alphanumeric filtering
3. **Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency) transforms text into numerical vectors
4. **Similarity Matching**: Cosine similarity compares user query with FAQ questions
5. **Response Selection**: The FAQ with highest similarity score is returned (if above threshold)

## Usage

Start the chatbot and type your questions:
```
You: What is machine learning?
Bot: Machine Learning is a subset of AI that learns from data.

You: What is Python?
Bot: Python is a popular programming language used in AI and data science.

You: exit
Bot: Goodbye!
```

## File Structure
- `main.py` - Main chatbot implementation
- `faq_data.csv` - FAQ dataset with questions and answers
- `requirements.txt` - Python dependencies
- `README.md` - Project documentation

## Customization

### Adding New FAQs
Edit `faq_data.csv` to add new questions and answers. The format is:
```csv
question,answer
Your question here,Your answer here
```

### Adjusting Similarity Threshold
In `main.py`, modify the threshold in `get_best_answer()` function:
```python
if best_score < 0.2:  # Adjust this value (0.0 to 1.0)
    return "Sorry, I couldn't find a suitable answer."
```

## Techniques Used
- **Regex**: Text tokenization and preprocessing
- **TF-IDF**: Text vectorization for feature extraction
- **Cosine Similarity**: Measuring text similarity
- **Pandas**: Data manipulation and CSV handling
- **Flask**: Web framework for the chat interface