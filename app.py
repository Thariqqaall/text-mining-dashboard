import streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ===== LOAD DATA =====
df = pd.read_csv("C:/Struktur Data/data.csv")

# ===== BASIC CHECK =====
st.write("Preview Data:")
st.write(df.head())

# ===== TITLE =====
st.set_page_config(page_title="Text Mining Dashboard", layout="centered")
st.title("📊 Dashboard Text Mining")
st.write("Analisis Sentimen dan Topic Modeling dari Data Quotes")

# ===== SENTIMENT =====
st.subheader("📈 Distribusi Sentimen")

sentiment_counts = df["sentiment"].value_counts()

fig1, ax1 = plt.subplots()
sentiment_counts.plot(kind='bar', ax=ax1)
ax1.set_xlabel("Sentimen")
ax1.set_ylabel("Jumlah")
ax1.set_title("Distribusi Sentimen")

st.pyplot(fig1)

# ===== POSITIVE & NEGATIVE TEXT =====
# pakai clean_text kalau ada, kalau tidak pakai text
col_text = "clean_text" if "clean_text" in df.columns else "text"

positive_text = df[df["sentiment"] == "positive"][col_text]
negative_text = df[df["sentiment"] == "negative"][col_text]

# ===== WORDCLOUD POSITIVE & NEGATIVE =====
col1, col2 = st.columns(2)

with col1:
    st.subheader("💚 Positive Words")
    text_pos = " ".join(positive_text.astype(str))
    wc_pos = WordCloud().generate(text_pos)

    fig_pos, ax_pos = plt.subplots()
    ax_pos.imshow(wc_pos)
    ax_pos.axis("off")
    st.pyplot(fig_pos)

with col2:
    st.subheader("❤️ Negative Words")
    text_neg = " ".join(negative_text.astype(str))
    wc_neg = WordCloud().generate(text_neg)

    fig_neg, ax_neg = plt.subplots()
    ax_neg.imshow(wc_neg)
    ax_neg.axis("off")
    st.pyplot(fig_neg)

# ===== TF-IDF =====
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df[col_text].astype(str))

# ===== LDA =====
lda = LatentDirichletAllocation(n_components=2, random_state=42)
lda.fit(X)

# ===== TOPIC MODELING =====
st.subheader("☁️ Topic Modeling (LDA)")

words = vectorizer.get_feature_names_out()

for i, topic in enumerate(lda.components_):
    st.write(f"Topik {i+1}")
    
    topic_words = {words[j]: topic[j] for j in topic.argsort()[-10:]}
    
    wc = WordCloud().generate_from_frequencies(topic_words)
    
    fig2, ax2 = plt.subplots()
    ax2.imshow(wc)
    ax2.axis("off")
    
    st.pyplot(fig2)