import re
import string
import joblib
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# ============================================
# Download NLTK Resources
# ============================================

nltk.download("stopwords")
nltk.download("wordnet")

# ============================================
# Load Dataset
# ============================================

print("Loading dataset...")

df = pd.read_csv("dataset/labeled_data.csv")

# Keep only required columns
df = df[["tweet", "class"]]

print("Dataset Loaded Successfully!")
print(f"Total Records: {len(df)}")

# ============================================
# Text Cleaning
# ============================================

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove usernames
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol
    text = text.replace("#", "")

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    words = text.split()

    cleaned = []

    for word in words:

        if word not in stop_words and len(word) > 1:

            cleaned.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned)

print("Cleaning text...")

df["clean_text"] = df["tweet"].apply(clean_text)

# ============================================
# TF-IDF Vectorization
# ============================================

print("Creating TF-IDF vectors...")

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=15000,
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["clean_text"])
y = df["class"]

# ============================================
# Train-Test Split
# ============================================

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ============================================
# Train Model
# ============================================

print("Training model...")

model = LogisticRegression(
    C=5.0,
    max_iter=3000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# ============================================
# Evaluation
# ============================================

print("Evaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"Accuracy : {accuracy*100:.2f}%")

print(f"Macro F1 Score    : {f1_score(y_test, predictions, average='macro'):.4f}")
print(f"Weighted F1 Score : {f1_score(y_test, predictions, average='weighted'):.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Hate Speech",
            "Offensive Language",
            "Neutral"
        ]
    )
)

print("\nConfusion Matrix:\n")

print(confusion_matrix(y_test, predictions))

# ============================================
# Save Model
# ============================================

print("\nSaving model...")

joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("✅ Model saved successfully!")
print("📁 model/model.pkl")

print("✅ Vectorizer saved successfully!")
print("📁 model/vectorizer.pkl")