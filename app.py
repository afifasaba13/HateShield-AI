from flask import Flask, render_template, request, jsonify
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (runs only the first time)
nltk.download("stopwords")
nltk.download("wordnet")

app = Flask(__name__)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

labels = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neutral"
}

# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = text.lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans("", "", string.punctuation))

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# -----------------------------
# Pages
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/dataset")
def dataset():
    return render_template("dataset.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

# -----------------------------
# Prediction API
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    text = data.get("text", "").strip()

    if text == "":
        return jsonify({
            "error": "Please enter some text."
        })

    cleaned = clean_text(text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = round(max(probabilities) * 100, 2)

    return jsonify({
        "prediction": labels[prediction],
        "confidence": confidence,
        "probabilities": {
            "Hate Speech": round(probabilities[0] * 100, 2),
            "Offensive Language": round(probabilities[1] * 100, 2),
            "Neutral": round(probabilities[2] * 100, 2)
        }
    })

# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)