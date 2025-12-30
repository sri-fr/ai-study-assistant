import faiss
import numpy as np

class VectorStore:
    def __init__(self, embedding_dim):
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.text_chunks = []

    def add(self, embeddings, chunks):
        self.index.add(np.array(embeddings).astype("float32"))
        self.text_chunks.extend(chunks)

    def search(self, query_embedding, top_k=2):
        D, I = self.index.search(
            np.array([query_embedding]).astype("float32"),
            top_k
        )
        return [self.text_chunks[i] for i in I[0]]
