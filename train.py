# train.py (for Colab training)
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# ================== NLTK setup ==================
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

def preprocess(text):
    """Clean and normalize text"""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Keep letters + numbers (so COVID-19 stays meaningful)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # Remove stopwords
    words = [word for word in text.split() if word not in stop_words]
    return ' '.join(words)

# ================== Load datasets ==================
# In Colab, just put Fake.csv and True.csv in /content
fake_news = pd.read_csv(r"C:\Users\Public\Documents\VS_Projects\Fake_news_detector\Fake.csv")
real_news = pd.read_csv(r"C:\Users\Public\Documents\VS_Projects\Fake_news_detector\True.csv")


fake_news["label"] = 0
real_news["label"] = 1

data = pd.concat([fake_news, real_news]).reset_index(drop=True)
data["content"] = (data["title"].astype(str) + " " + data["text"].astype(str)).apply(preprocess)

# ================== TF-IDF ==================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data["content"])
y = data["label"]

# ================== Train/test split ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ================== Train model ==================
model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(X_train, y_train)

# ================== Evaluate ==================
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("✅ F1 Score:", f1_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ================== Save model + vectorizer ==================
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model and vectorizer saved successfully!")
