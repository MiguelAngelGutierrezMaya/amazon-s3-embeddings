import os

from src.domain.services.embeddings import EmbeddingsService
from src.domain.models.embedding import Embedding

from langchain_openai import OpenAIEmbeddings


class OpenAIServiceImpl(EmbeddingsService):
    """
    OpenAI embedding service implementation.
    
    This service handles the actual communication with OpenAI's embedding API
    using the LangChain OpenAI integration. It implements the EmbeddingsService
    interface defined in the domain layer.
    """
    
    def __init__(self):
        """
        Initialize the OpenAI embedding service.
        
        Sets up the OpenAI embeddings client with the text-embedding-3-small model.
        The API key is automatically retrieved from environment variables by LangChain.
        
        Raises:
            Exception: If the OpenAI API key is not properly configured or
                      if there are issues initializing the embeddings client.
        """
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
        )

    def embed(self, text: str) -> Embedding:
        """
        Generate an embedding vector for the given text using OpenAI's API.
        
        This method calls OpenAI's text-embedding-3-small model to generate
        a vector representation of the input text.
        
        Args:
            text (str): The input text to be embedded. Should not be empty.
            
        Returns:
            Embedding: An embedding object containing the vector representation
                      of the input text as a list of floating-point numbers.
                      
        Raises:
            Exception: If the API call fails due to network issues, authentication
                      problems, rate limiting, or invalid input. The original
                      exception is re-raised to maintain error context.
        """
        try:
            vector = self.embeddings.embed_query(text)
            return Embedding(embedding=vector)
        except Exception as e:
            raise e
