# S3 Embeddings Search Example
# =============================
# This script demonstrates how to search for similar vectors in AWS S3 Vector Search
# using the clean architecture implementation. It showcases:
# - Text embedding generation for search queries
# - Vector similarity search in AWS S3 Vector Search
# - Result processing and display
# - Cross-provider search capabilities (OpenAI and Google embeddings)

from dotenv import load_dotenv
from src.infrastructure.presentation.embeddings import embed_text
from src.infrastructure.presentation.databases import search_vector

# Load environment variables from .env file
# Required variables: AWS_REGION, AWS credentials, OPENAI_API_KEY, GOOGLE_API_KEY
load_dotenv()


def _generate_user_text(user: dict) -> str:
    """
    Generate structured text representation for a user.

    This function creates the same consistent text format used during registration
    to ensure that search queries match the format of stored vectors. This is
    crucial for accurate similarity matching.

    Args:
        user (dict): User data containing 'name', 'email', and 'role' fields.

    Returns:
        str: Formatted text representation of the user, identical to registration format.
    """
    return f"""# User: {user['name']}
    - Email: {user['email']}
    - Role: {user['role']}
    """


def _generate_category_text(category: dict) -> str:
    """
    Generate structured text representation for a category.

    This function creates the same consistent text format used during registration
    to ensure that search queries match the format of stored vectors.

    Args:
        category (dict): Category data containing 'name' and 'description' fields.

    Returns:
        str: Formatted text representation of the category, identical to registration format.
    """
    return f"""# Category: {category['name']}
    - Description: {category['description']}
    """


def main():
    """
    Main demonstration function for vector similarity search.

    This function demonstrates the complete workflow for searching vectors:
    1. Create search query data (users and categories)
    2. Generate structured text representations (same format as registration)
    3. Create embeddings using the same providers used for registration
    4. Perform similarity search in AWS S3 Vector Search
    5. Process and display search results

    The example shows how to search in both OpenAI and Google embedding indexes
    and demonstrates that the same text will find similar vectors.
    """
    print("=== S3 Embeddings Vector Search Demo ===\n")

    # Sample user data for search query
    # This represents a user we want to find similar matches for
    # In a real application, this could be a new user or a search query
    user_1 = {"name": "John Doe", "email": "john.doe@example.com", "role": "user"}

    print("=== Searching for Similar Users (OpenAI Index) ===")

    # Generate the same structured text format used during registration
    # This ensures consistency between registration and search embeddings
    text = _generate_user_text(user_1)

    # Create embedding using the same provider (OpenAI) used for the target index
    # This is crucial: search embeddings must use the same provider as stored embeddings
    response = embed_text(text, "openai")

    # Display search progress (showing first 10 dimensions for brevity)
    print(f"Searching user: {user_1['email']}, vector: {response['embedding'][:10]}...")

    # Perform similarity search in the OpenAI user embeddings index
    # The metadata must include the bucket_name for AWS S3 operations
    results = search_vector(
        "users-open-ai",  # Index name matching registration
        response["embedding"],  # Query embedding vector
        {**user_1, "bucket_name": "data-buckets"},  # Search metadata
    )

    # Display and process search results
    print(f"Search results for user '{user_1['name']}':")
    if results:
        for i, result in enumerate(results, 1):
            # Extract metadata and similarity information from results
            metadata = result.get("metadata", {})
            distance = result.get("distance", "N/A")
            print(f"  {i}. Name: {metadata.get('name', 'Unknown')}")
            print(f"     Email: {metadata.get('email', 'Unknown')}")
            print(f"     Role: {metadata.get('role', 'Unknown')}")
            print(f"     Similarity Distance: {distance}")
            print()
    else:
        print("  No similar users found.")

    print("\n" + "=" * 50 + "\n")

    # Sample category data for search query
    # This demonstrates searching in a different index with a different provider
    category_1 = {"name": "Category 1", "description": "Category 1 description"}

    print("=== Searching for Similar Categories (Google Index) ===")

    # Generate structured text for category search
    text = _generate_category_text(category_1)

    # Create embedding using Google provider (matching the target index)
    # Note: Different provider for different data type and index
    response = embed_text(text, "google")

    # Display search progress
    print(
        f"Searching category: {category_1['name']}, vector: {response['embedding'][:10]}..."
    )

    # Perform similarity search in the Google category embeddings index
    results = search_vector(
        "categories-google-gemini",  # Index name for Google embeddings
        response["embedding"],  # Query embedding vector
        {**category_1, "bucket_name": "data-buckets"},  # Search metadata
    )

    # Display and process category search results
    print(f"Search results for category '{category_1['name']}':")
    if results:
        for i, result in enumerate(results, 1):
            # Extract metadata and similarity information from results
            metadata = result.get("metadata", {})
            distance = result.get("distance", "N/A")
            print(f"  {i}. Name: {metadata.get('name', 'Unknown')}")
            print(f"     Description: {metadata.get('description', 'Unknown')}")
            print(f"     Similarity Distance: {distance}")
            print()
    else:
        print("  No similar categories found.")

    print("\n=== Search Complete ===")
    print("Similarity search has been performed on both indexes")
    print("Results show the most similar vectors based on embedding similarity")

    # Additional information for users
    print("\nNotes:")
    print("- Lower distance values indicate higher similarity")
    print("- Results are ordered by similarity (most similar first)")
    print("- Each index uses a different embedding provider for comparison")


# Entry point: run the main function when script is executed directly
if __name__ == "__main__":
    main()
