from sentence_transformers import SentenceTransformer
import nltk
from nltk.tokenize import sent_tokenize

# Safe download (Windows fix)
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
    nltk.download("punkt_tab")

model = SentenceTransformer("all-MiniLM-L6-v2")

def chunk_text(text, max_sentences=2):
    sentences = sent_tokenize(text)
    chunks = []

    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i:i + max_sentences])
        if chunk.strip():
            chunks.append(chunk)

    return chunks

def create_embeddings(chunks):
    return model.encode(chunks)
