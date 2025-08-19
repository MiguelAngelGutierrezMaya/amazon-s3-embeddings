from typing import TypedDict


class Embedding(TypedDict):
    """
    Represents an embedding vector with its associated data.
    
    This TypedDict defines the structure for embedding objects used throughout
    the application. It ensures type safety when working with embedding vectors.
    
    Attributes:
        embedding (list[float]): A list of floating-point numbers representing
                               the embedding vector dimensions.
    """
    embedding: list[float]
