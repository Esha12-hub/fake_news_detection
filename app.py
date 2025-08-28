# app.py
import streamlit as st
import pandas as pd
import joblib
import re
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ================== NLTK setup ==================
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# ================== Preprocess function ==================
def preprocess(text, for_wordcloud=False):
    """
    Preprocess text:
    - Lowercase
    - Keep letters (and numbers for prediction)
    - Remove stopwords only if not for WordCloud
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    words = text.split()
    if not for_wordcloud:
        words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# ================== Load model & vectorizer ==================
try:
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except FileNotFoundError:
    st.error("Model or vectorizer not found. Please make sure model.pkl and vectorizer.pkl are in the project folder.")
    st.stop()

# ================== Page Config ==================
st.set_page_config(
    page_title="📰 Fake News Detector",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== Animated Gradient Background & CSS ==================
st.markdown(
    """
    <style>
    /* Full-screen animated gradient background */
    .stApp {
        background: linear-gradient(-45deg, #ff9a9e, #fad0c4, #a18cd1, #fbc2eb);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
    }
    @keyframes gradientBG {
        0% {background-position: 0% 50%;}
        50% {background-position: 100% 50%;}
        100% {background-position: 0% 50%;}
    }

    /* Streamlit elements styling */
    .stTextArea>div>div>textarea {background-color: rgba(255,255,255,0.85); color: #073642; font-size:16px;}
    .stButton>button {background-color: #ff6f61; color: white; font-weight: bold; font-size:16px;}
    .stSuccess>div {background-color: #d4edda !important; color: #155724 !important;}
    .stError>div {background-color: #f8d7da !important; color: #721c24 !important;}
    .stWarning>div {background-color: #fff3cd !important; color: #856404 !important;}
    </style>
    """,
    unsafe_allow_html=True
)

# ================== Header ==================
st.markdown("## 📰 Fake News Detection App")
st.markdown(
    "<p style='color:#ffffff;font-size:18px;'>Check if a news article is <b>Fake</b> or <b>Real</b>. Paste your news below!</p>",
    unsafe_allow_html=True
)

# ================== Input Section ==================
st.markdown("### ✏️ Enter News Article")
user_input = st.text_area("", height=200)

if st.button("Predict"):
    if user_input.strip():
        processed = preprocess(user_input)
        features = vectorizer.transform([processed])
        prediction = model.predict(features)[0]

        if prediction == 1:
            st.success("✅ This looks like REAL news!")
            st.balloons()
        else:
            st.error("❌ This looks like FAKE news!")

        st.info(f"📝 Processed text:\n{processed}")
    else:
        st.warning("⚠️ Please enter some text before predicting.")

# ================== Word Clouds ==================
st.markdown("### 🌐 Word Clouds from Dataset")

if st.button("Generate Word Clouds"):
    try:
        # Load CSVs
        fake_news = pd.read_csv(r"C:\Users\Public\Documents\VS_Projects\Fake_news_detector\Fake.csv").fillna('')
        real_news = pd.read_csv(r"C:\Users\Public\Documents\VS_Projects\Fake_news_detector\True.csv").fillna('')

        # Combine text for WordCloud (keep stopwords for better visualization)
        fake_text = " ".join((fake_news["title"] + " " + fake_news["text"]).astype(str))
        real_text = " ".join((real_news["title"] + " " + real_news["text"]).astype(str))

        fake_text = preprocess(fake_text, for_wordcloud=True)
        real_text = preprocess(real_text, for_wordcloud=True)

        # Generate WordClouds with max_words to speed up
        fake_wc = WordCloud(width=600, height=400, max_words=200, background_color="#ffe6e6", colormap="Reds").generate(fake_text)
        real_wc = WordCloud(width=600, height=400, max_words=200, background_color="#e6ffe6", colormap="Greens").generate(real_text)

        # Display side by side
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("❌ Fake News")
            fig1, ax1 = plt.subplots(figsize=(6,4))
            ax1.imshow(fake_wc, interpolation="bilinear")
            ax1.axis("off")
            st.pyplot(fig1)

        with col2:
            st.subheader("✅ Real News")
            fig2, ax2 = plt.subplots(figsize=(6,4))
            ax2.imshow(real_wc, interpolation="bilinear")
            ax2.axis("off")
            st.pyplot(fig2)

    except FileNotFoundError:
        st.error("Fake.csv or True.csv not found in the project folder.")
