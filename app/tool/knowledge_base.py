import glob
import os
import pickle
from typing import Dict, List, Optional

import numpy as np
from pydantic import Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.logger import logger
from app.tool.base import BaseTool

# Constants
KNOWLEDGE_DIR = "workspace/knowledge_base"
INDEX_FILE = os.path.join(KNOWLEDGE_DIR, "tfidf_index.pkl")


class KnowledgeBase:
    """
    Simple file-based RAG system.
    Stores text chunks and uses TF-IDF for retrieval.
    """

    def __init__(self):
        self.documents = []  # List of text chunks
        self.metadatas = []  # List of dicts (source, pages, etc.)
        self.vectorizer = None
        self.tfidf_matrix = None

        os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
        self.load_index()

    def load_index(self):
        if os.path.exists(INDEX_FILE):
            try:
                with open(INDEX_FILE, "rb") as f:
                    data = pickle.load(f)
                    self.documents = data["documents"]
                    self.metadatas = data["metadatas"]
                    self.vectorizer = data["vectorizer"]
                    self.tfidf_matrix = data["tfidf_matrix"]
                logger.info(f"Loaded knowledge base with {len(self.documents)} chunks.")
            except Exception as e:
                logger.error(f"Failed to load index: {e}")

    def save_index(self):
        try:
            with open(INDEX_FILE, "wb") as f:
                pickle.dump(
                    {
                        "documents": self.documents,
                        "metadatas": self.metadatas,
                        "vectorizer": self.vectorizer,
                        "tfidf_matrix": self.tfidf_matrix,
                    },
                    f,
                )
            logger.info("Saved knowledge base index.")
        except Exception as e:
            logger.error(f"Failed to save index: {e}")

    def add_document(self, text: str, metadata: Dict):
        """
        Splits text into chunks and adds to the knowledge base.
        Rebuilds the index.
        """
        # Simple chunking by paragraphs or fixed size
        chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 100]

        for chunk in chunks:
            self.documents.append(chunk)
            self.metadatas.append(metadata)

        # Re-build TF-IDF index
        if self.documents:
            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.tfidf_matrix = self.vectorizer.fit_transform(self.documents)
            self.save_index()

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve top_k relevant chunks for the query.
        """
        if not self.vectorizer or self.tfidf_matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Get top_k indices
        related_docs_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for i in related_docs_indices:
            if similarities[i] > 0.1:  # Minimum threshold
                results.append(
                    {
                        "content": self.documents[i],
                        "metadata": self.metadatas[i],
                        "score": float(similarities[i]),
                    }
                )
        return results


# Singleton instance
kb = KnowledgeBase()


class AddToKnowledgeBase(BaseTool):
    name: str = "add_to_knowledge_base"
    description: str = (
        "Add a text document to the RAG knowledge base for future retrieval."
    )

    def execute(self, text: str, source: str, title: str = "Untitled") -> str:
        """
        Adds text to the KG.
        """
        metadata = {"source": source, "title": title}
        kb.add_document(text, metadata)
        return f"Added document '{title}' from {source} with {len(text)} chars."


class RetrieveKnowledge(BaseTool):
    name: str = "retrieve_knowledge"
    description: str = "Search the knowledge base for relevant information."

    def execute(self, query: str) -> str:
        """
        Retrieves relevant chunks.
        """
        results = kb.retrieve(query)
        if not results:
            return "No relevant information found in the knowledge base."

        formatted = ""
        for i, res in enumerate(results, 1):
            formatted += f"--- Result {i} (Score: {res['score']:.2f}) ---\n"
            formatted += (
                f"Source: {res['metadata']['title']} ({res['metadata']['source']})\n"
            )
            formatted += f"Content: {res['content']}\n\n"

        return formatted
