import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys
import string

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
    """
    Find the best matching FAQ answer for a user query.
    
    Args:
        user_query (str): The user's question
        threshold (float): Minimum similarity score to return an answer (default: 0.2)
    
    Returns:
        str: The best matching answer or a fallback message
    """
    if not user_query or user_query.strip() == "":
        return "Please enter a valid question."
    
    processed_query = preprocess(user_query)
    
    if not processed_query:
        return "Sorry, I couldn't process your question."
    
    try:
        query_vector = vectorizer.transform([processed_query])
        similarity_scores = cosine_similarity(query_vector, faq_vectors)
        
        best_match_index = similarity_scores.argmax()
        best_score = similarity_scores[0, best_match_index]
        
        if best_score < threshold:
            return "Sorry, I couldn't find a suitable answer. Please try rephrasing your question."
        
        return faq_df.iloc[best_match_index]["answer"]
    except Exception as e:
        print(f"Error during similarity matching: {e}")
        return "Sorry, an error occurred while processing your question."

def chat_interface():
    """Run the interactive chat interface."""
    print("=" * 50)
    print("FAQ CHATBOT")
    print("Type 'exit' or 'quit' to end the conversation")
    print("=" * 50)
    print(f"\nI have {len(faq_df)} FAQs loaded. Ask me anything about AI, ML, and related topics!\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['exit', 'quit']:
                print("\nBot: Goodbye! Have a great day!")
                break
            
            if not user_input:
                print("Bot: Please enter a question.")
                continue
            
            response = get_best_answer(user_input)
            print(f"Bot: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\nBot: Goodbye! Have a great day!")
            break
        except Exception as e:
            print(f"Bot: An error occurred: {e}\n")

if __name__ == "__main__":
    chat_interface()