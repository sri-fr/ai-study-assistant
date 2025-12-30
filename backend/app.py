from flask import Flask, request, jsonify
from flask_cors import CORS
import os

from pdf_utils import extract_text_from_pdf
from embedding_utils import chunk_text, create_embeddings, model
from vector_store import VectorStore
from evaluation_utils import evaluate_answer
from question_generator import generate_questions

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

vector_store = None


@app.route("/")
def home():
    return "AI Study Assistant Backend Running 🚀"


# =========================
# PDF UPLOAD
# =========================
@app.route("/upload-pdf", methods=["POST"])
def upload_pdf():
    global vector_store

    if "pdf" not in request.files:
        return jsonify({"error": "No PDF uploaded"}), 400

    pdf = request.files["pdf"]
    pdf_path = os.path.join(UPLOAD_FOLDER, pdf.filename)
    pdf.save(pdf_path)

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        return jsonify({"error": "No readable text found"}), 400

    chunks = chunk_text(text, max_sentences=2)
    embeddings = create_embeddings(chunks)

    vector_store = VectorStore(embeddings.shape[1])
    vector_store.add(embeddings, chunks)

    return jsonify({
        "message": "PDF processed & AI brain ready",
        "chunks": len(chunks)
    })


# =========================
# ASK QUESTION
# =========================
@app.route("/ask", methods=["POST"])
def ask_question():
    global vector_store

    if not vector_store:
        return jsonify({"error": "Upload PDF first"}), 400

    question = request.json.get("question", "").strip()
    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400

    query_embedding = model.encode(question)
    results = vector_store.search(query_embedding, top_k=2)

    answer = " ".join(results)[:800]

    return jsonify({
    "message": "Question received. Write your answer and click Evaluate."
    })



# =========================
# EVALUATE ANSWER
# =========================
@app.route("/evaluate", methods=["POST"])
def evaluate_student_answer():
    global vector_store

    if not vector_store:
        return jsonify({"error": "Upload PDF first"}), 400

    data = request.json
    question = data.get("question", "").strip()
    student_answer = data.get("student_answer", "").strip()

    if not question or not student_answer:
        return jsonify({"error": "Question and answer required"}), 400

    query_embedding = model.encode(question)
    reference_chunks = vector_store.search(query_embedding, top_k=2)
    reference_answer = " ".join(reference_chunks)[:800]

    evaluation = evaluate_answer(
        student_answer,
        reference_answer,
        model
    )

    return jsonify({
        "reference_answer": reference_answer,
        "evaluation": evaluation
    })


# =========================
# AUTO QUESTION GENERATOR
# =========================
@app.route("/generate-questions", methods=["GET"])
def auto_generate_questions():
    global vector_store

    if not vector_store:
        return jsonify({"error": "Upload PDF first"}), 400

    questions = generate_questions(vector_store.text_chunks)
    return jsonify(questions)


if __name__ == "__main__":
    app.run(debug=True)
