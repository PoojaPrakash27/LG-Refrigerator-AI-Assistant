import os
from langchain_openai import OpenAIEmbeddings

def get_embeddings_model(api_key: str):
    """
    Initializes and returns the OpenAI Embeddings model.

    Args:
        api_key: The OpenAI API key.

    Returns:
        An instance of OpenAIEmbeddings.
    """
    if not api_key:
         raise ValueError("OpenAI API key is not provided.")

    embeddings = OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")
    print("Initialized OpenAI Embeddings model.")
    return embeddings

if __name__ == '__main__':
    pass 