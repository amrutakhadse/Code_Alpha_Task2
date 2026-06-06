from flask import Flask, render_template, request, jsonify
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys
import os
import string

app = Flask(__name__)

# Simple stopwords list (common English stopwords)
STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it',
    "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
    'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with',
    'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
    'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've",
    'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn',
    "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't",
    'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}

# Load FAQ data
try:
    faq_df = pd.read_csv("faq_data.csv")
except FileNotFoundError:
    print("Error: faq_data.csv not found. Please ensure the file exists.")
    sys.exit(1)
except Exception as e:
    print(f"Error loading FAQ data: {e}")
    sys.exit(1)

def preprocess(text):
    """Preprocess text by tokenizing, removing stopwords, and cleaning."""
    if not text or pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Expand common abbreviations
    abbreviations = {
        'ai': 'artificial intelligence',
        'ml': 'machine learning',
        'dl': 'deep learning',
        'nlp': 'natural language processing',
        'cv': 'computer vision'
    }
    for abbr, full in abbreviations.items():
        text = re.sub(r'\b' + abbr + r'\b', full, text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Tokenize using regex (simpler than NLTK, no download required)
    tokens = re.findall(r'\b\w+\b', text)
    
    # Remove stopwords and non-alphanumeric tokens
    tokens = [word for word in tokens if word.isalnum() and word not in STOP_WORDS]
    
    return " ".join(tokens)

# Preprocess FAQ questions
faq_df["processed_question"] = faq_df["question"].apply(preprocess)

# TF-IDF Vectorization
try:
    vectorizer = TfidfVectorizer()
    faq_vectors = vectorizer.fit_transform(faq_df["processed_question"])
except Exception as e:
    print(f"Error during vectorization: {e}")
    sys.exit(1)

def get_best_answer(user_query, threshold=0.2):
    """Find the best matching FAQ answer for a user query."""
    if not user_query or user_query.strip() == "":
        return {"answer": "Please enter a valid question.", "confidence": 0}
    
    processed_query = preprocess(user_query)
    
    if not processed_query:
        return {"answer": "Sorry, I couldn't process your question.", "confidence": 0}
    
    try:
        query_vector = vectorizer.transform([processed_query])
        similarity_scores = cosine_similarity(query_vector, faq_vectors)
        
        best_match_index = similarity_scores.argmax()
        best_score = similarity_scores[0, best_match_index]
        
        if best_score < threshold:
            return {"answer": "Sorry, I couldn't find a suitable answer. Please try rephrasing your question.", "confidence": float(best_score)}
        
        return {
            "answer": faq_df.iloc[best_match_index]["answer"],
            "confidence": float(best_score),
            "matched_question": faq_df.iloc[best_match_index]["question"]
        }
    except Exception as e:
        return {"answer": "Sorry, an error occurred while processing your question.", "confidence": 0}

@app.route('/')
def home():
    """Render the home page with chat interface."""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """API endpoint for chatbot responses."""
    try:
        data = request.get_json()
        user_query = data.get('message', '').strip()
        
        if not user_query:
            return jsonify({"error": "No message provided"}), 400
        
        response = get_best_answer(user_query)
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/faqs', methods=['GET'])
def get_faqs():
    """API endpoint to get all FAQs."""
    try:
        faqs = faq_df[['question', 'answer']].to_dict(orient='records')
        return jsonify({"faqs": faqs, "count": len(faqs)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
