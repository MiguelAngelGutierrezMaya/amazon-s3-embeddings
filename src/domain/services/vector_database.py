from abc import ABC, abstractmethod


class VectorDatabaseService(ABC):
    """
    Abstract base class for vector database services.
    
    This interface defines the contract for vector database services in the domain layer.
    Services handle the actual communication with external vector storage systems.
    """
    
    @abstractmethod
    def register_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> None:
        """
        Register a vector in the external vector database service.
        
        Args:
            index_name (str): The name of the vector index where the vector will be stored.
            vector (list[float]): The embedding vector to be registered.
            metadata (dict): Additional metadata associated with the vector.
                           Must include 'key' and 'bucket_name' fields for AWS S3.
                           
        Raises:
            Exception: If the vector registration fails due to service issues,
                      network problems, or invalid parameters.
        """
        pass

    @abstractmethod
    def search_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> list[dict]:
        """
        Search for similar vectors in the external vector database service.
        
        Args:
            index_name (str): The name of the vector index to search in.
            vector (list[float]): The query vector for similarity search.
            metadata (dict): Search parameters and filters.
                           Must include 'bucket_name' field for AWS S3.
                           
        Returns:
            list[dict]: A list of similar vectors with their metadata and similarity scores.
                       Each dict contains vector information, metadata, and distance/similarity score.
                       
        Raises:
            Exception: If the vector search fails due to service issues,
                      network problems, or invalid parameters.
        """
        pass
