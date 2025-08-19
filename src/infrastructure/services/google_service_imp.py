import os
from src.domain.services.embeddings import EmbeddingsService
from src.domain.models.embedding import Embedding

from dotenv import load_dotenv

load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings


class GoogleServiceImpl(EmbeddingsService):
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )

    def embed(self, text: str) -> Embedding:
        try:
            vector = self.embeddings.embed_query(text, output_dimensionality=1536)
            return Embedding(embedding=vector)
        except Exception as e:
            raise e
