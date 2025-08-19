from src.domain.controllers.vector_database import VectorDatabaseController
from src.domain.services.vector_database import VectorDatabaseService


class AWSVectorDatabaseControllerImp(VectorDatabaseController):
    """
    AWS S3 Vector Search implementation of the vector database controller.
    
    This controller handles vector database operations specifically for AWS S3 Vector Search.
    It acts as an adapter between the domain layer and the AWS vector database service.
    """
    
    def __init__(self, vector_database_service: VectorDatabaseService):
        """
        Initialize the AWS vector database controller with a service.
        
        Args:
            vector_database_service (VectorDatabaseService): The service responsible for
                                                           communicating with AWS S3 Vector Search.
        """
        self.vector_database_service = vector_database_service

    def register_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> None:
        """
        Register a vector in AWS S3 Vector Search.
        
        This method delegates the vector registration to the AWS service
        while maintaining the controller's responsibility for coordinating
        the operation.
        
        Args:
            index_name (str): The name of the vector index in AWS S3.
            vector (list[float]): The embedding vector to be registered.
            metadata (dict): Additional metadata for the vector.
                           Must include 'key' and 'bucket_name' fields.
                           
        Raises:
            Exception: If the vector registration fails due to AWS service issues,
                      network problems, or invalid parameters.
        """
        self.vector_database_service.register_vector(index_name, vector, metadata)

    def search_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> list[dict]:
        """
        Search for similar vectors in AWS S3 Vector Search.
        
        This method delegates the vector search to the AWS service
        while maintaining the controller's responsibility for coordinating
        the operation.
        
        Args:
            index_name (str): The name of the vector index to search in AWS S3.
            vector (list[float]): The query vector for similarity search.
            metadata (dict): Search parameters and filters.
                           Must include 'bucket_name' field.
                           
        Returns:
            list[dict]: A list of similar vectors with their metadata and similarity scores
                       as returned by AWS S3 Vector Search.
                       
        Raises:
            Exception: If the vector search fails due to AWS service issues,
                      network problems, or invalid parameters.
        """
        return self.vector_database_service.search_vector(index_name, vector, metadata)
