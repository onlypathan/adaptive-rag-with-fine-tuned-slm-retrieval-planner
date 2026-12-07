import os
import weaviate
from dotenv import load_dotenv
from contextlib import contextmanager
from weaviate.classes.init import Auth, AdditionalConfig, Timeout
from src.config import (
    WEAVIATE_HTTP_HOST,
    WEAVIATE_HTTP_PORT,
    WEAVIATE_HTTP_SECURE,
    WEAVIATE_GRPC_HOST,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_GRPC_SECURE
)

load_dotenv()

def get_weaviate_client() -> weaviate.WeaviateClient:
    """
        Create and return an authenticated Weaviate client.

        Returns:
            A connected Weaviate client configured with the project endpoints
            and timeout settings.

        Raises:
            ValueError: If ``WEAVIATE_API_KEY`` is not defined.
    """
    api_key = os.getenv("WEAVIATE_API_KEY")

    if not api_key:
        raise ValueError(
            "WEAVIATE_API_KEY is not set. Add it to your .env file."
        )

    client = weaviate.connect_to_custom(
        http_host=WEAVIATE_HTTP_HOST,
        http_port=WEAVIATE_HTTP_PORT,
        http_secure=WEAVIATE_HTTP_SECURE,
        grpc_host=WEAVIATE_GRPC_HOST,
        grpc_port=WEAVIATE_GRPC_PORT,
        grpc_secure=WEAVIATE_GRPC_SECURE,
        auth_credentials=Auth.api_key(api_key),
        additional_config=AdditionalConfig(timeout=Timeout(init=30, query=60, insert=120)),
    )

    return client

@contextmanager
def weaviate_session():
    """
        Provide a connected Weaviate client and ensure it is closed afterward.

        Yields:
            A connected Weaviate client.
    """
    client = get_weaviate_client()
    try:
        yield client
    finally:
        client.close()