from abc import ABC, abstractmethod


class VectorDatabaseController(ABC):
    """
    Abstract base class for vector database controllers.
    
    This interface defines the contract for vector database operations in the domain layer.
    Concrete implementations should be provided in the infrastructure layer.
    """
    
    @abstractmethod
    def register_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> None:
        """
        Register a vector in the vector database.
        
        Args:
            index_name (str): The name of the vector index where the vector will be stored.
            vector (list[float]): The embedding vector to be registered.
            metadata (dict): Additional metadata associated with the vector.
                           Must include 'key' and 'bucket_name' fields.
                           
        Raises:
            Exception: If the vector registration fails.
        """
        pass

    @abstractmethod
    def search_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> list[dict]:
        """
        Search for similar vectors in the vector database.
        
        Args:
            index_name (str): The name of the vector index to search in.
            vector (list[float]): The query vector for similarity search.
            metadata (dict): Search parameters and filters.
                           Must include 'bucket_name' field.
                           
        Returns:
            list[dict]: A list of similar vectors with their metadata and similarity scores.
                       Each dict contains vector information and associated metadata.
                       
        Raises:
            Exception: If the vector search fails.
        """
        pass
