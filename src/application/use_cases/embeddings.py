from abc import ABC, abstractmethod
from src.domain.controllers.embeddings import EmbeddingsController
from src.domain.models.embedding import Embedding


class EmbeddingsUseCase(ABC):
    """
    Abstract base class for embedding use cases.
    
    This interface defines the contract for embedding use cases in the application layer.
    Use cases orchestrate business logic and coordinate between controllers.
    """
    
    @abstractmethod
    def execute(self, text: str) -> Embedding:
        """
        Execute the embedding generation use case.
        
        Args:
            text (str): The input text to be embedded.
            
        Returns:
            Embedding: An embedding object containing the vector representation.
            
        Raises:
            Exception: If the embedding generation process fails.
        """
        pass


class EmbeddingsUseCaseImpl(EmbeddingsUseCase):
    """
    Concrete implementation of the embeddings use case.
    
    This class implements the business logic for generating embeddings by
    coordinating with the appropriate embedding controller.
    """
    
    def __init__(self, embeddings_controller: EmbeddingsController):
        """
        Initialize the embeddings use case with a controller.
        
        Args:
            embeddings_controller (EmbeddingsController): The controller responsible
                                                         for handling embedding operations.
        """
        self.embeddings_controller = embeddings_controller

    def execute(self, text: str) -> Embedding:
        """
        Execute the embedding generation process.
        
        This method delegates the embedding generation to the appropriate controller
        while maintaining the separation of concerns defined by the clean architecture.
        
        Args:
            text (str): The input text to be embedded.
            
        Returns:
            Embedding: An embedding object containing the vector representation
                      of the input text.
                      
        Raises:
            Exception: If the embedding generation fails at the controller level.
        """
        return self.embeddings_controller.embed(text)
