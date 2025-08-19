# S3 Embeddings Project

A comprehensive Python project demonstrating the implementation of text embeddings with AWS S3 vector storage using clean architecture principles (Onion Architecture).

## 🏗️ Architecture Overview

This project follows the **Onion Architecture** pattern, providing a clean separation of concerns and high testability. The architecture consists of four main layers:

```
┌─────────────────────────────────────────┐
│           Infrastructure Layer           │
│  ┌─────────────────────────────────────┐ │
│  │         Application Layer           │ │
│  │  ┌─────────────────────────────────┐ │ │
│  │  │         Domain Layer           │ │ │
│  │  │  ┌─────────────────────────────┐ │ │ │
│  │  │  │         Models             │ │ │ │
│  │  │  └─────────────────────────────┘ │ │ │
│  │  └─────────────────────────────────┘ │ │
│  └─────────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

### Layer Breakdown

- **Domain Layer**: Contains business logic, models, and abstract interfaces
- **Application Layer**: Contains use cases and orchestrates domain operations
- **Infrastructure Layer**: Contains external service implementations (AWS S3, OpenAI, Google)
- **Presentation Layer**: Contains API facades and entry points

## 🚀 Features

- **Multiple Embedding Providers**: Support for OpenAI and Google (Gemini) embeddings
- **AWS S3 Vector Storage**: Efficient vector storage and retrieval using AWS S3 Vector Search
- **Clean Architecture**: Highly maintainable and testable code structure
- **Type Safety**: Full TypeScript-style type hints for better code reliability
- **Extensible Design**: Easy to add new embedding providers or storage backends

## 📋 Prerequisites

- Python 3.8+
- AWS Account with S3 Vector Search enabled
- OpenAI API Key (optional)
- Google AI API Key (optional)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd s3-embeddings
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   # AWS Configuration
   AWS_REGION=us-east-1
   AWS_ACCESS_KEY_ID=your_access_key
   AWS_SECRET_ACCESS_KEY=your_secret_key
   
   # OpenAI Configuration (optional)
   OPENAI_API_KEY=your_openai_api_key
   
   # Google AI Configuration (optional)
   GOOGLE_API_KEY=your_google_api_key
   ```

## 📖 Usage

### Basic Example - Registering Vectors

The `main.py` file demonstrates how to register vectors in the database:

```python
from dotenv import load_dotenv
from src.infrastructure.presentation.embeddings import embed_text
from src.infrastructure.presentation.databases import register_vector

load_dotenv()

# Create embeddings and register vectors
user = {"name": "John Doe", "email": "john.doe@example.com", "role": "user"}
text = f"User: {user['name']} - Email: {user['email']} - Role: {user['role']}"

# Generate embedding using OpenAI
response = embed_text(text, "openai")

# Register vector in AWS S3
register_vector(
    "users-open-ai",
    response["embedding"],
    {
        **user,
        "key": user["email"],
        "bucket_name": "data-buckets",
    }
)
```

### Basic Example - Searching Vectors

The `search.py` file demonstrates how to search for similar vectors:

```python
from src.infrastructure.presentation.databases import search_vector

# Search for similar vectors
results = search_vector(
    "users-open-ai",
    response["embedding"],
    {"bucket_name": "data-buckets"}
)
```

### Running the Examples

```bash
# Register vectors
python main.py

# Search vectors
python search.py
```

## 🏛️ Project Structure

```
src/
├── domain/                     # Domain Layer
│   ├── models/                # Domain models and entities
│   │   └── embedding.py       # Embedding model definition
│   ├── controllers/           # Abstract controller interfaces
│   │   ├── embeddings.py      # Embeddings controller interface
│   │   └── vector_database.py # Vector database controller interface
│   └── services/              # Abstract service interfaces
│       ├── embeddings.py      # Embeddings service interface
│       └── vector_database.py # Vector database service interface
├── application/               # Application Layer
│   └── use_cases/            # Business use cases
│       ├── embeddings.py     # Embedding use case implementations
│       └── vector_databases.py # Vector database use case implementations
└── infrastructure/           # Infrastructure Layer
    ├── controllers/          # Concrete controller implementations
    │   ├── openai_controller_imp.py
    │   ├── google_controller_imp.py
    │   └── aws_vector_db_controller_imp.py
    ├── services/            # External service implementations
    │   ├── openai_service_imp.py
    │   ├── google_service_imp.py
    │   └── aws_vector_db_service_imp.py
    └── presentation/        # API facades and entry points
        ├── embeddings.py    # Embeddings API facade
        └── databases.py     # Vector database API facade
```

## 🔧 Supported Providers

### Embedding Providers

1. **OpenAI**
   - Model: `text-embedding-3-small`
   - Configuration: Requires `OPENAI_API_KEY`

2. **Google (Gemini)**
   - Configuration: Requires `GOOGLE_API_KEY`

### Vector Storage

1. **AWS S3 Vector Search**
   - Requires AWS credentials and S3 Vector Search enabled
   - Supports metadata filtering and similarity search

## 🧪 Architecture Benefits

- **Dependency Inversion**: High-level modules don't depend on low-level modules
- **Single Responsibility**: Each class has a single, well-defined purpose
- **Open/Closed Principle**: Easy to extend with new providers without modifying existing code
- **Interface Segregation**: Clients depend only on interfaces they use
- **Testability**: Easy to mock dependencies for unit testing

## 🔄 Adding New Providers

To add a new embedding provider:

1. Create a service implementation in `infrastructure/services/`
2. Create a controller implementation in `infrastructure/controllers/`
3. Update the provider mapping in `infrastructure/presentation/embeddings.py`

Example:
```python
# infrastructure/services/new_provider_service.py
class NewProviderService(EmbeddingsService):
    def embed(self, text: str) -> Embedding:
        # Implementation here
        pass
```

## 📝 API Reference

### Embeddings API

```python
embed_text(text: str, provider: str) -> dict
```
- **text**: The text to embed
- **provider**: Either "openai" or "google"
- **Returns**: Dictionary with embedding vector

### Vector Database API

```python
register_vector(index_name: str, vector: list[float], metadata: dict) -> None
```
- **index_name**: Name of the vector index
- **vector**: The embedding vector
- **metadata**: Additional metadata (must include "key" and "bucket_name")

```python
search_vector(index_name: str, vector: list[float], metadata: dict) -> list[dict]
```
- **index_name**: Name of the vector index
- **vector**: Query vector for similarity search
- **metadata**: Search metadata (must include "bucket_name")
- **Returns**: List of similar vectors with metadata

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- AWS S3 Vector Search for efficient vector storage
- OpenAI for embedding models
- Google AI for Gemini embeddings
- Clean Architecture principles by Robert C. Martin
