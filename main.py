# S3 Embeddings Registration Example
# ====================================
# This script demonstrates how to register vectors in AWS S3 Vector Search
# using the clean architecture implementation. It showcases:
# - Text embedding generation with different providers (OpenAI, Google)
# - Vector registration in AWS S3 Vector Search
# - Structured text formatting for consistent embeddings

from dotenv import load_dotenv
from src.infrastructure.presentation.embeddings import embed_text
from src.infrastructure.presentation.databases import register_vector

# Load environment variables from .env file
# Required variables: AWS_REGION, AWS credentials, OPENAI_API_KEY, GOOGLE_API_KEY
load_dotenv()


def _generate_user_text(user: dict) -> str:
    """
    Generate structured text representation for a user.
    
    This function creates a consistent text format for user data that will be
    used to generate embeddings. The structured format ensures that similar
    users will have similar embeddings.
    
    Args:
        user (dict): User data containing 'name', 'email', and 'role' fields.
        
    Returns:
        str: Formatted text representation of the user.
    """
    return f"""# User: {user['name']}
    - Email: {user['email']}
    - Role: {user['role']}
    """


def _generate_category_text(category: dict) -> str:
    """
    Generate structured text representation for a category.
    
    This function creates a consistent text format for category data that will be
    used to generate embeddings. The structured format ensures that similar
    categories will have similar embeddings.
    
    Args:
        category (dict): Category data containing 'name' and 'description' fields.
        
    Returns:
        str: Formatted text representation of the category.
    """
    return f"""# Category: {category['name']}
    - Description: {category['description']}
    """


def main():
    """
    Main demonstration function for vector registration.
    
    This function demonstrates the complete workflow for registering vectors:
    1. Create sample data (users and categories)
    2. Generate structured text representations
    3. Create embeddings using different providers
    4. Register vectors in AWS S3 Vector Search with metadata
    
    The example shows how to use both OpenAI and Google embedding providers
    and store them in separate indexes for comparison purposes.
    """
    # Sample user data for demonstration
    # In a real application, this would come from a database or API
    user_1 = {"name": "John Doe", "email": "john.doe@example.com", "role": "user"}
    user_2 = {"name": "Jane Doe", "email": "jane.doe@example.com", "role": "user"}

    users = [
        user_1,
        user_2,
    ]

    # Process each user: generate text, create embedding, and register vector
    print("=== Registering User Vectors with OpenAI ===")
    for user in users:
        # Generate structured text representation
        text = _generate_user_text(user)
        
        # Create embedding using OpenAI's text-embedding-3-small model
        response = embed_text(text, "openai")
        
        # Display progress information (showing first 10 dimensions for brevity)
        print(
            f"Registering user: {user['email']}, vector: {response['embedding'][:10]}..."
        )
        
        # Register the vector in AWS S3 Vector Search
        # The metadata includes all user data plus required AWS S3 fields
        register_vector(
            "users-open-ai",  # Index name for OpenAI user embeddings
            response["embedding"],  # The actual embedding vector
            {
                **user,  # Include all original user data as metadata
                "key": user["email"],  # Unique identifier required by AWS S3
                "bucket_name": "data-buckets",  # AWS S3 bucket name
            },
        )

    # Sample category data for demonstration
    # This shows how different data types can be embedded and stored
    category_1 = {"name": "Category 1", "description": "Category 1 description"}
    category_2 = {"name": "Category 2", "description": "Category 2 description"}

    categories = [
        category_1,
        category_2,
    ]

    # Process each category: generate text, create embedding, and register vector
    print("\n=== Registering Category Vectors with Google ===")
    for category in categories:
        # Generate structured text representation
        text = _generate_category_text(category)
        
        # Create embedding using Google's Gemini embedding model
        # This demonstrates using a different provider for different data types
        response = embed_text(text, "google")
        
        # Display progress information
        print(
            f"Registering category: {category['name']}, vector: {response['embedding'][:10]}..."
        )
        
        # Register the vector in AWS S3 Vector Search
        # Note: Different index name to separate from user embeddings
        register_vector(
            "categories-google-gemini",  # Index name for Google category embeddings
            response["embedding"],  # The actual embedding vector
            {
                **category,  # Include all original category data as metadata
                "key": category["name"],  # Unique identifier
                "bucket_name": "data-buckets",  # AWS S3 bucket name
            },
        )

    print("\n=== Vector Registration Complete ===")
    print("Vectors have been successfully registered in AWS S3 Vector Search")
    print("You can now use search.py to perform similarity searches")


# Entry point: run the main function when script is executed directly
if __name__ == "__main__":
    main()
