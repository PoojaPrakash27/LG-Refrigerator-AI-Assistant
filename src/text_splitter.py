
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_text(documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Splits a list of documents into smaller chunks.

    Args:
        documents: A list of Document objects.
        chunk_size: The maximum size of each chunk.
        chunk_overlap: The number of characters to overlap between chunks.

    Returns:
        A list of Document objects representing the chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True
    )
    all_splits = text_splitter.split_documents(documents)
    print(f"Split documents into {len(all_splits)} chunks.")
    return all_splits

if __name__ == '__main__':
    # Example usage (requires dummy Document objects)
    from langchain_core.documents import Document
    dummy_docs = [
        Document(page_content="This is a long sentence that needs to be split into smaller chunks for processing.", metadata={"source": "dummy", "page": 1}),
        Document(page_content="Another sentence to test the text splitter functionality.", metadata={"source": "dummy", "page": 2}),
    ]
    chunks = split_text(dummy_docs, chunk_size=50, chunk_overlap=10)
    print(chunks) # Print the resulting chunks
