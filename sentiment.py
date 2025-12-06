import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

nltk.download('stopwords')

# --------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------
df = pd.read_csv("E://foordeliver//aids//Project//DS tasks//tk 4//twitter_training.csv", header = None)   # rename your file accordingly
df.columns = ["tweet_id", "entity", "sentiment", "text"]
print(df.head())
print(df.info())

# IMPORTANT: ensure columns are named "text" and "sentiment"
df = df.rename(columns={"Sentiment": "sentiment", "Text": "text"})

# --------------------------------------------------------------
# 2. CLEAN TEXT FUNCTION
# --------------------------------------------------------------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)       # Remove links
    text = re.sub(r"@\w+|#", '', text)                        # Remove mentions, hashtags
    text = re.sub(r"[^A-Za-z\s]", '', text)                   # Keep only letters
    text = re.sub(r"\s+", ' ', text).strip()                  # Remove extra spaces
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text

df["clean_text"] = df["text"].apply(clean_text)

# --------------------------------------------------------------
# 3. EDA - EXPLORATORY DATA ANALYSIS
# --------------------------------------------------------------

# Sentiment distribution
plt.figure(figsize=(6,4))
sns.countplot(x=df["sentiment"])
plt.title("Sentiment Distribution")
plt.show()

# WordCloud per sentiment
for sentiment in df["sentiment"].unique():
    plt.figure(figsize=(7,5))
    wc = WordCloud(width=600, height=400).generate(" ".join(df[df["sentiment"]==sentiment]["clean_text"]))
    plt.imshow(wc)
    plt.title(f"WordCloud for {sentiment}")
    plt.axis("off")
    plt.show()

# --------------------------------------------------------------
# 4. VECTORIZE TEXT
# --------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean_text"]).toarray()
y = df["sentiment"]

# --------------------------------------------------------------
# 5. TRAIN / TEST SPLIT
# --------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# --------------------------------------------------------------
# 6. MODEL – LOGISTIC REGRESSION
# --------------------------------------------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# --------------------------------------------------------------
# 7. PREDICT & EVALUATE
# --------------------------------------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
