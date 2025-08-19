from abc import ABC, abstractmethod
from src.domain.controllers.vector_database import VectorDatabaseController


class VectorDatabasesUseCase(ABC):
    """
    Abstract base class for vector database use cases.
    
    This interface defines the contract for vector database use cases in the application layer.
    Use cases orchestrate business logic for vector storage and retrieval operations.
    """
    
    @abstractmethod
    def register_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> None:
        """
        Register a vector in the vector database.
        
        Args:
            index_name (str): The name of the vector index.
            vector (list[float]): The embedding vector to register.
            metadata (dict): Additional metadata for the vector.
            
        Raises:
            Exception: If the vector registration fails.
        """
        pass

    @abstractmethod
    def search_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> list[dict]:
        """
        Search for similar vectors in the database.
        
        Args:
            index_name (str): The name of the vector index to search.
            vector (list[float]): The query vector for similarity search.
            metadata (dict): Search parameters and filters.
            
        Returns:
            list[dict]: List of similar vectors with metadata and scores.
            
        Raises:
            Exception: If the vector search fails.
        """
        pass


class VectorDatabasesUseCaseImpl(VectorDatabasesUseCase):
    """
    Concrete implementation of the vector databases use case.
    
    This class implements the business logic for vector database operations by
    coordinating with the appropriate vector database controller.
    """
    
    def __init__(self, vector_database_controller: VectorDatabaseController):
        """
        Initialize the vector databases use case with a controller.
        
        Args:
            vector_database_controller (VectorDatabaseController): The controller responsible
                                                                  for handling vector database operations.
        """
        self.vector_database_controller = vector_database_controller

    def register_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> None:
        """
        Register a vector in the vector database.
        
        This method delegates the vector registration to the appropriate controller
        while maintaining the separation of concerns defined by the clean architecture.
        
        Args:
            index_name (str): The name of the vector index where the vector will be stored.
            vector (list[float]): The embedding vector to be registered.
            metadata (dict): Additional metadata associated with the vector.
                           Must include required fields for the specific implementation.
                           
        Raises:
            Exception: If the vector registration fails at the controller level.
        """
        return self.vector_database_controller.register_vector(
            index_name, vector, metadata
        )

    def search_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> list[dict]:
        """
        Search for similar vectors in the vector database.
        
        This method delegates the vector search to the appropriate controller
        while maintaining the separation of concerns defined by the clean architecture.
        
        Args:
            index_name (str): The name of the vector index to search in.
            vector (list[float]): The query vector for similarity search.
            metadata (dict): Search parameters and filters.
                           Must include required fields for the specific implementation.
                           
        Returns:
            list[dict]: A list of similar vectors with their metadata and similarity scores.
                       The exact structure depends on the underlying vector database implementation.
                       
        Raises:
            Exception: If the vector search fails at the controller level.
        """
        return self.vector_database_controller.search_vector(
            index_name, vector, metadata
        )