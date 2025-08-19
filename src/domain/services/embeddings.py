from abc import ABC, abstractmethod
from src.domain.models.embedding import Embedding


class EmbeddingsService(ABC):
    """
    Abstract base class for embedding services.
    
    This interface defines the contract for embedding services in the domain layer.
    Services handle the actual communication with external embedding providers.
    """
    
    @abstractmethod
    def embed(self, text: str) -> Embedding:
        """
        Generate an embedding vector for the given text using external services.
        
        Args:
            text (str): The input text to be embedded.
            
        Returns:
            Embedding: An embedding object containing the vector representation
                      of the input text.
                      
        Raises:
            Exception: If the embedding generation fails due to service issues,
                      network problems, or invalid input.
        """
        pass
