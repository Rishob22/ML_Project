import pandas as pd
import numpy as np
import nltk
import re

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/election_bias.csv")
df['label'] = df['label'].map({'Bias': 1, 'No Bias': 0})

# -----------------------------
# Text Cleaning
# -----------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words and len(w) > 2]
    return " ".join(words)

df['clean_sentence'] = df['sentence'].apply(clean_text)

# -----------------------------
# TF-IDF (for word importance)
# -----------------------------
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(df['clean_sentence'])

# -----------------------------
# Load GloVe
# -----------------------------
def load_glove(path):
    glove = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            glove[word] = vector
    return glove

glove = load_glove("glove/glove.6B.100d.txt")
VECTOR_SIZE = 100

# -----------------------------
# TF-IDF weighted GloVe sentence vectors
# -----------------------------
def sentence_vector(sentence, tfidf_row):
    words = sentence.split()
    vec = np.zeros(VECTOR_SIZE)
    weight_sum = 0

    for word in words:
        if word in glove:
            idx = tfidf.vocabulary_.get(word)
            if idx is not None:
                weight = tfidf_row[0, idx]
                vec += glove[word] * weight
                weight_sum += weight

    if weight_sum != 0:
        vec /= weight_sum

    return vec

X = np.array([
    sentence_vector(sent, tfidf_matrix[i])
    for i, sent in enumerate(df['clean_sentence'])
])

y = df['label'].values

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# SVM Classifier (better for text)
# -----------------------------
model = SVC(kernel='linear', class_weight='balanced')
model.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
