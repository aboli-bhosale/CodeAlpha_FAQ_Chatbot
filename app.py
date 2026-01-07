from flask import Flask, render_template, request
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

with open("faqs.json") as f:
    faqs = json.load(f)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

@app.route("/", methods=["GET", "POST"])
def index():
    response = ""
    if request.method == "POST":
        user_question = request.form["question"]
        user_vec = vectorizer.transform([user_question])
        similarity = cosine_similarity(user_vec, X)
        index = similarity.argmax()
        response = answers[index]
    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(debug=True)
