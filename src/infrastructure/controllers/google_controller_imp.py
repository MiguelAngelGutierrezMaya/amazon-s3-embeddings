from src.domain.controllers.embeddings import EmbeddingsController
from src.domain.services.embeddings import EmbeddingsService
from src.domain.models.embedding import Embedding


class GoogleControllerImpl(EmbeddingsController):
    def __init__(self, embedding_service: EmbeddingsService):
        self.embedding_service = embedding_service

    def embed(self, text: str) -> Embedding:
        return self.embedding_service.embed(text)
