from src.application.use_cases.vector_databases import VectorDatabasesUseCaseImpl
from src.infrastructure.controllers.aws_vector_db_controller_imp import (
    AWSVectorDatabaseControllerImp,
)
from src.infrastructure.services.aws_vector_db_service_imp import (
    AWSVectorDatabaseServiceImp,
)


def register_vector(index_name: str, vector: list[float], metadata: dict) -> None:
    """
    Register a vector in the vector database.
    
    This is the main entry point for vector registration in the application.
    It handles the complete vector storage workflow through the clean architecture
    layers using AWS S3 Vector Search as the storage backend.
    
    Args:
        index_name (str): The name of the vector index where the vector will be stored.
                         This should be a descriptive name that groups related vectors.
        vector (list[float]): The embedding vector to be registered.
                             Should be a list of floating-point numbers.
        metadata (dict): Additional metadata associated with the vector.
                        Must include:
                        - 'key': Unique identifier for the vector
                        - 'bucket_name': AWS S3 bucket name for storage
                        Can include additional fields for filtering and retrieval.
                        
    Raises:
        Exception: If vector registration fails due to AWS service issues,
                  authentication problems, network issues, or missing required
                  metadata fields.
                  
    Example:
        >>> register_vector(
        ...     "users-openai",
        ...     [0.1, 0.2, 0.3, ...],
        ...     {
        ...         "key": "user123",
        ...         "bucket_name": "my-vectors",
        ...         "name": "John Doe",
        ...         "role": "admin"
        ...     }
        ... )
    """
    vector_databases_use_case = VectorDatabasesUseCaseImpl(
        AWSVectorDatabaseControllerImp(AWSVectorDatabaseServiceImp())
    )
    vector_databases_use_case.register_vector(index_name, vector, metadata)


def search_vector(index_name: str, vector: list[float], metadata: dict) -> list[dict]:
    """
    Search for similar vectors in the vector database.
    
    This is the main entry point for vector similarity search in the application.
    It handles the complete vector search workflow through the clean architecture
    layers using AWS S3 Vector Search as the search backend.
    
    Args:
        index_name (str): The name of the vector index to search in.
                         Should match an existing index created during registration.
        vector (list[float]): The query vector for similarity search.
                             Should have the same dimensions as stored vectors.
        metadata (dict): Search parameters and filters.
                        Must include:
                        - 'bucket_name': AWS S3 bucket name where vectors are stored
                        Can include additional fields for filtering (if supported).
                        
    Returns:
        list[dict]: A list of similar vectors with their metadata and similarity scores.
                   Each dict contains:
                   - Vector data and associated metadata
                   - Distance/similarity score
                   - All metadata fields that were stored with the vector
                   Results are ordered by similarity (most similar first).
                   
    Raises:
        Exception: If vector search fails due to AWS service issues,
                  authentication problems, network issues, or missing required
                  metadata fields.
                  
    Example:
        >>> results = search_vector(
        ...     "users-openai",
        ...     [0.1, 0.2, 0.3, ...],
        ...     {"bucket_name": "my-vectors"}
        ... )
        >>> for result in results:
        ...     print(f"Found: {result['metadata']['name']} (score: {result['distance']})")
    """
    vector_databases_use_case = VectorDatabasesUseCaseImpl(
        AWSVectorDatabaseControllerImp(AWSVectorDatabaseServiceImp())
    )
    return vector_databases_use_case.search_vector(index_name, vector, metadata)
