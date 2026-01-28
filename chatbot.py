import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

synonym_map = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "dl": "deep learning"
}

allowed_single_terms = ["ai", "ml", "nlp", "dl"]

allowed_keywords = [
    "artificial", "intelligence",
    "machine", "learning",
    "natural", "language", "processing",
    "deep", "chatbot"
]

faqs = {
    "artificial intelligence":
        "Artificial Intelligence is the simulation of human intelligence by machines.",

    "machine learning":
        "Machine learning is a subset of AI that allows systems to learn from data.",

    "natural language processing":
        "Natural Language Processing enables machines to understand human language.",

    "deep learning":
        "Deep learning uses neural networks with multiple layers to analyze data.",

    "chatbot":
        "A chatbot is a software application that simulates human conversation."
}

def preprocess(text):
    text = text.lower()

    # Expand abbreviations
    for short, full in synonym_map.items():
        text = text.replace(short, full)

    tokens = word_tokenize(text)
    tokens = [
        word for word in tokens
        if word not in stop_words and word not in string.punctuation
    ]
    return " ".join(tokens)

questions = list(faqs.keys())
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

def suggest_questions():
    return list(faqs.keys())


def chatbot_response(user_input):
    processed_input = preprocess(user_input)

    # Allow single-word abbreviations like "ai", "ml", "nlp", "dl"
    if len(processed_input.split()) < 2 and processed_input not in allowed_single_terms:
        return None

    # Domain guard (prevents generic questions)
    if not any(word in processed_input for word in allowed_keywords):
        return None

    # TF-IDF similarity
    user_vector = vectorizer.transform([processed_input])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)[0]

    # Ambiguity check (top-2 scores too close)
    top_two = sorted(similarity_scores, reverse=True)[:2]
    if len(top_two) > 1 and (top_two[0] - top_two[1]) < 0.1:
        return None

    best_match_index = similarity_scores.argmax()
    confidence = similarity_scores[best_match_index]

    # Strong confidence threshold
    if confidence >= 0.45:
        return faqs[questions[best_match_index]]
    else:
        return None
