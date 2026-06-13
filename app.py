import re
import json
from collections import defaultdict

from flask import Flask, render_template, request

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# تحميل موارد NLTK (مرة واحدة)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

# -----------------------------
# LOAD DOCUMENTS FROM FILE
# -----------------------------
def load_documents(path="data/documents.json"):
    docs = {}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

        for item in data:
            # 🔥 تحسين: Boost للعنوان
            docs[item["id"]] = (item["title"] * 3) + " " + item["content"]

    return docs


# -----------------------------
# PREPROCESSING
# -----------------------------
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)

    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]

    return tokens


def tokenizer(text):
    return preprocess_text(text)


# -----------------------------
# INVERTED INDEX
# -----------------------------
def build_inverted_index(docs):
    index = defaultdict(set)

    for doc_id, text in docs.items():
        for t in preprocess_text(text):
            index[t].add(doc_id)

    return index


# -----------------------------
# TF-IDF
# -----------------------------
def build_tfidf(docs):

    if not docs:
        docs = {1: "default text for search engine testing system"}

    doc_ids = list(docs.keys())
    texts = list(docs.values())

    vectorizer = TfidfVectorizer(tokenizer=tokenizer)
    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix, doc_ids, texts


# -----------------------------
# SEARCH ENGINE
# -----------------------------
def search(query, docs, index, vectorizer, matrix, doc_ids, texts):

    tokens = preprocess_text(query)

    candidates = set()
    for t in tokens:
        candidates |= index.get(t, set())

    if not candidates:
        return []

    indices = [doc_ids.index(d) for d in candidates if d in doc_ids]

    if not indices:
        return []

    # 🔥 تحسين: استخدام query بعد preprocessing
    query_vec = vectorizer.transform([" ".join(tokens)])

    sims = cosine_similarity(query_vec, matrix[indices]).flatten()

    results = sorted(
        zip([doc_ids[i] for i in indices],
            [texts[i] for i in indices],
            sims),
        key=lambda x: x[2],
        reverse=True
    )

    return results


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate_results(results, relevant_flags, k=5):

    if not results:
        return 0, 0

    k = min(k, len(results))

    relevant_docs = [
        doc_id for (doc_id, _, _), flag in zip(results[:k], relevant_flags)
        if flag == "relevant"
    ]

    precision = len(relevant_docs) / k

    total_relevant = relevant_flags.count("relevant")
    recall = len(relevant_docs) / total_relevant if total_relevant > 0 else 0

    return precision, recall


# -----------------------------
# LOAD + BUILD SYSTEM
# -----------------------------
documents = load_documents()

print("Loaded docs:", len(documents))

inverted_index = build_inverted_index(documents)
vectorizer, matrix, doc_ids, texts = build_tfidf(documents)


# -----------------------------
# FLASK APP
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def home():

    results = []
    precision = None
    recall = None

    if request.method == "POST":

        # ===== SEARCH =====
        if "query" in request.form:

            query = request.form["query"]

            results = search(query,
                             documents,
                             inverted_index,
                             vectorizer,
                             matrix,
                             doc_ids,
                             texts)

        # ===== EVALUATION =====
        elif "evaluate" in request.form:

            doc_ids_list = request.form.getlist("doc_ids")
            scores_list = request.form.getlist("scores")
            texts_list = request.form.getlist("texts")

            results = list(zip(
                list(map(int, doc_ids_list)),
                texts_list,
                list(map(float, scores_list))
            ))

            relevance = []

            for doc_id in doc_ids_list:
                if request.form.get(f"relevant_{doc_id}") == "1":
                    relevance.append("relevant")
                else:
                    relevance.append("not_relevant")

            precision, recall = evaluate_results(results, relevance)

    return render_template("index.html",
                           results=results,
                           precision=precision,
                           recall=recall)


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)