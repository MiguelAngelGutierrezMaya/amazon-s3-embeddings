from src.domain.services.vector_database import VectorDatabaseService
import boto3
import os


class AWSVectorDatabaseServiceImp(VectorDatabaseService):
    """
    AWS S3 Vector Search service implementation.
    
    This service handles the actual communication with AWS S3 Vector Search service
    using the boto3 client. It implements the VectorDatabaseService interface
    defined in the domain layer.
    """
    
    def __init__(self):
        """
        Initialize the AWS S3 Vector Search service.
        
        Sets up the boto3 client for S3 Vector Search using the configured AWS region.
        The AWS credentials are automatically retrieved from environment variables
        or AWS configuration files.
        
        Raises:
            Exception: If AWS credentials are not properly configured or
                      if there are issues initializing the boto3 client.
        """
        region = os.getenv("AWS_REGION")
        self.s3vectors = boto3.client("s3vectors", region_name=region)

    def register_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> None:
        """
        Register a vector in AWS S3 Vector Search.
        
        This method stores a vector with its associated metadata in the specified
        S3 vector index. The vector is stored with float32 precision.
        
        Args:
            index_name (str): The name of the vector index in AWS S3.
            vector (list[float]): The embedding vector to be registered.
            metadata (dict): Additional metadata for the vector.
                           Must include 'key' (unique identifier) and 'bucket_name'.
                           These fields will be extracted and used for S3 operations.
                           
        Raises:
            Exception: If the vector registration fails due to AWS service issues,
                      authentication problems, network issues, or missing required
                      metadata fields. Error details are logged before re-raising.
        """
        try:
            key = metadata.pop("key")
            bucket_name = metadata.pop("bucket_name")

            self.s3vectors.put_vectors(
                vectorBucketName=bucket_name,
                indexName=index_name,
                vectors=[
                    {
                        "key": key,
                        "data": {"float32": vector},
                        "metadata": metadata,
                    }
                ],
            )
        except Exception as e:
            print(f"Error registering vector: {e}")
            raise e

    def search_vector(
        self, index_name: str, vector: list[float], metadata: dict
    ) -> list[dict]:
        """
        Search for similar vectors in AWS S3 Vector Search.
        
        This method performs a similarity search in the specified S3 vector index
        and returns the top K most similar vectors with their metadata and distances.
        
        Args:
            index_name (str): The name of the vector index to search in AWS S3.
            vector (list[float]): The query vector for similarity search.
            metadata (dict): Search parameters and filters.
                           Must include 'bucket_name' field which will be extracted
                           and used for S3 operations.
                           
        Returns:
            list[dict]: A list of similar vectors from AWS S3 Vector Search.
                       Each dict contains:
                       - Vector data and metadata
                       - Distance/similarity score
                       - Associated metadata
                       The exact structure depends on AWS S3 Vector Search response format.
                       
        Raises:
            Exception: If the vector search fails due to AWS service issues,
                      authentication problems, network issues, or missing required
                      metadata fields.
                      
        Note:
            - Returns top 3 similar vectors (topK=3)
            - Includes distance scores and metadata in results
            - Metadata filtering is available but currently commented out
        """
        try:
            bucket_name = metadata.pop("bucket_name")
            response = self.s3vectors.query_vectors(
                vectorBucketName=bucket_name,
                indexName=index_name,
                # filter={
                #     "role": {
                #         "$eq": metadata["role"],
                #     }
                # },
                queryVector={"float32": vector},
                topK=3,
                returnDistance=True,
                returnMetadata=True,
            )
            return response["vectors"]
        except Exception as e:
            raise e
