from abc import ABC, abstractmethod
from src.domain.models.embedding import Embedding


class EmbeddingsController(ABC):
    """
    Abstract base class for embedding controllers.
    
    This interface defines the contract for embedding controllers in the domain layer.
    Concrete implementations should be provided in the infrastructure layer.
    """
    
    @abstractmethod
    def embed(self, text: str) -> Embedding:
        """
        Generate an embedding vector for the given text.
        
        Args:
            text (str): The input text to be embedded.
            
        Returns:
            Embedding: An embedding object containing the vector representation
                      of the input text.
                      
        Raises:
            Exception: If the embedding generation fails.
        """
        pass
