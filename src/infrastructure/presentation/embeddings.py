from src.domain.controllers.embeddings import EmbeddingsController
from src.infrastructure.controllers.google_controller_imp import GoogleControllerImpl
from src.infrastructure.controllers.openai_controller_imp import OpenAIControllerImpl
from src.infrastructure.services.google_service_imp import GoogleServiceImpl
from src.infrastructure.services.openai_service_imp import OpenAIServiceImpl
from src.application.use_cases.embeddings import EmbeddingsUseCaseImpl


def _generate_openai_controller() -> EmbeddingsController:
    """
    Create and configure an OpenAI embeddings controller.
    
    This factory function creates a complete OpenAI embedding controller
    with its associated service implementation.
    
    Returns:
        EmbeddingsController: A configured OpenAI controller ready for use.
        
    Raises:
        Exception: If OpenAI service initialization fails.
    """
    return OpenAIControllerImpl(OpenAIServiceImpl())


def _generate_google_controller() -> EmbeddingsController:
    """
    Create and configure a Google (Gemini) embeddings controller.
    
    This factory function creates a complete Google embedding controller
    with its associated service implementation.
    
    Returns:
        EmbeddingsController: A configured Google controller ready for use.
        
    Raises:
        Exception: If Google service initialization fails.
    """
    return GoogleControllerImpl(GoogleServiceImpl())


def embed_text(text: str, provider: str) -> list[float]:
    """
    Generate an embedding vector for the given text using the specified provider.
    
    This is the main entry point for embedding generation in the application.
    It supports multiple embedding providers and handles the complete embedding
    workflow through the clean architecture layers.
    
    Args:
        text (str): The input text to be embedded. Should not be empty.
        provider (str): The embedding provider to use. Supported values:
                       - "openai": Use OpenAI's text-embedding-3-small model
                       - "google": Use Google's Gemini embedding model
                       
    Returns:
        list[float]: The embedding vector as a list of floating-point numbers.
                    The dimension depends on the chosen provider:
                    - OpenAI: 1536 dimensions
                    - Google: Provider-specific dimensions
                    
    Raises:
        ValueError: If the provider is not supported.
        Exception: If embedding generation fails due to API issues,
                  authentication problems, or network issues.
                  
    Example:
        >>> embedding = embed_text("Hello, world!", "openai")
        >>> print(f"Embedding dimension: {len(embedding)}")
        Embedding dimension: 1536
    """

    if provider not in ["openai", "google"]:
        raise ValueError(f"Invalid provider: {provider}")

    map_controllers = {
        "openai": _generate_openai_controller,
        "google": _generate_google_controller,
    }

    embedding_use_case = EmbeddingsUseCaseImpl(map_controllers[provider]())

    return embedding_use_case.execute(text)
