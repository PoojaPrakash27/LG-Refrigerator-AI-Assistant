import os
import asyncio


# Import functions from your modules
from data_loader import load_data
from text_splitter import split_text
from embedder import get_embeddings_model
from vector_store import initialize_vector_store, add_documents_to_store, get_retriever
from rag_chain import create_rag_chain, run_rag_chain

PDF_FILE_PATH = "/Users/poojaburlyprakash/Library/Mobile Documents/com~apple~CloudDocs/Documents/Tech/AI_ML/RAG_Prompt_Eng_Project/LG_Refrigerator_RAG/data/OWNERS_MANUAL_REF_NA0_MFL70761715_12_250704_00_OM_WEB_EN.pdf"
VECTOR_DB_PATH = "/Users/poojaburlyprakash/Library/Mobile Documents/com~apple~CloudDocs/Documents/Tech/AI_ML/RAG_Prompt_Eng_Project/LG_Refrigerator_RAG/data/chroma_db" 

async def main():
    # Loading Open AI API key from environment variables
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY not found. Please set it as an environment variable.")


    # 1. Generate embeddings
    print("\n")
    print("============================= STAGE 1 =============================")
    embeddings_model = get_embeddings_model(openai_api_key)
    print("===================================================================")
    print("\n")

    # 2. Store embeddings (or load existing)
    # Check if the vector store already exists to avoid re-embedding every time
    # This is a simple check, a more robust approach might be needed for larger projects
    print("\n")
    print("============================= STAGE 2 =============================")

    if not os.path.exists(VECTOR_DB_PATH) or not os.listdir(VECTOR_DB_PATH):
        print("Vector store not found or is empty. Creating and populating...")

        # 2a. Load data
        if not os.path.exists(PDF_FILE_PATH):
            print(f"Error: PDF file not found at {PDF_FILE_PATH}")
            return
        print("\n")
        print("============================= STAGE 2a =============================")
        documents = load_data(PDF_FILE_PATH)
        print("===================================================================")
        print("\n")

        # 2b. Split into chunks
        print("\n")
        print("============================= STAGE 2b =============================")
        chunks = split_text(documents, chunk_size=1000, chunk_overlap=200)
        print("===================================================================")
        print("\n")

        vector_store = initialize_vector_store(embeddings_model, VECTOR_DB_PATH)
        add_documents_to_store(vector_store, chunks)
        
    else:
        print(f"Loading existing vector store from {VECTOR_DB_PATH}")
        # To load an existing store, Chroma DB needs to be re-initialized with the same embedding function and persist_directory
        vector_store = initialize_vector_store(embeddings_model, VECTOR_DB_PATH)
    
    print("===================================================================")
    print("\n") 

    # 3. Get retriever
    print("\n")
    print("============================= STAGE 3 =============================")
    retriever = get_retriever(vector_store, search_type="similarity", k=4) # Adjust k as needed
    print("===================================================================")
    print("\n") 

    # 6. Create RAG chain
    print("\n")
    print("============================= STAGE 4 =============================")
    rag_chain = create_rag_chain(retriever, openai_api_key)
    print("===================================================================")
    print("\n") 

    # 7. Run with Gradio interface 
    from gradio_interface import create_interface 
    iface = await create_interface(rag_chain, run_rag_chain)
    iface.launch(debug=True)

    # # 8. Run RAG 
    # print("\n")
    # print("============================= FINAL ANSWER =============================")
    # query = "How can I replace the water filter in the refrigerator?" # Replace with your query
    # answer = await run_rag_chain(rag_chain, run_rag_chain)
    # print(answer)
    # print("===================================================================")
    # print("\n") 

    


if __name__ == "__main__":
    # To run the main async function
    asyncio.run(main())
