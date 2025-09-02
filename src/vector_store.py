from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

def initialize_vector_store(embedding_function: Embeddings, persist_directory: str):
    """
    Initializes and returns a Chroma vector store.

    Args:
        embedding_function: The embedding function to use.
        persist_directory: The directory to save the vector store data.

    Returns:
        An instance of Chroma vector store.
    """
    vector_store = Chroma(
        collection_name="Owners-Manual-Collections",
        embedding_function=embedding_function,
        persist_directory=persist_directory,
    )
    print(f"Initialized Chroma vector store at {persist_directory}")
    return vector_store

def add_documents_to_store(vector_store: Chroma, documents: list[Document]):
    """
    Adds a list of documents to the vector store.

    Args:
        vector_store: The Chroma vector store instance.
        documents: A list of Document objects to add.

    Returns:
        A list of IDs for the added documents.
    """
    print(f"Adding {len(documents)} documents to the vector store...")
    ids = vector_store.add_documents(documents=documents)
    print(f"Added {len(ids)} documents.")
    return ids

def get_retriever(vector_store: Chroma, search_type: str = "similarity", k: int = 4):
    """
    Gets a retriever from the vector store.

    Args:
        vector_store: The Chroma vector store instance.
        search_type: The type of search (e.g., "similarity").
        k: The number of documents to retrieve.

    Returns:
        A retriever instance.
    """
    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )
    print(f"Created retriever with search_type='{search_type}' and k={k}")
    return retriever


if __name__ == '__main__':
    pass