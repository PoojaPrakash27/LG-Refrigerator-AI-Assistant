import os
from langchain_community.document_loaders import PyPDFLoader

def load_data(file_path: str):
    """
    Loads documents from a specified file path using PyPDFLoader.

    Args:
        file_path: The path to the document file.

    Returns:
        A list of loaded documents.
    """
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    print(f"Loaded {len(docs)} documents from {file_path}")
    return docs

if __name__ == '__main__':
    pass
