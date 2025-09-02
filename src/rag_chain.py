from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever


def create_rag_chain(retriever: BaseRetriever, api_key: str):
    """
    Creates and returns the RAG chain for question answering.

    Args:
        retriever: The retriever instance to use.
        api_key: The OpenAI API key.

    Returns:
        A retrieval chain instance.
    """
    if not api_key:
         raise ValueError("OpenAI API key is not provided.")

    llm = ChatOpenAI(api_key=api_key, model_name="gpt-4o-mini", temperature=0)
    print("Initialized ChatOpenAI model.")

    prompt = ChatPromptTemplate.from_template("""
    You are an AI assistant whose task is to answer queries to user questions regarding the LG refrigerator.
    - Provide concise and clear answers
    - Keep the tone friendly and professional
    - Answer the the user questions based ONLY on the context provided below
    - Do NOT make assumptions if you don't know the answer
    - Ask follow-up questions if you need more information from the user
    - Offer to connect the user to a human assistant if you don't know the answer

    Context:
    <context>
    {context}
    </context>

    Question: {input}
    """)

    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    print("Created RAG retrieval chain.")
    return retrieval_chain

async def run_rag_chain(retrieval_chain, query: str):
    """
    Runs the RAG chain asynchronously with a given query.

    Args:
        retrieval_chain: The retrieval chain instance.
        query: The user's question.

    Returns:
        The response from the RAG chain.
    """
    print(f"Running RAG chain for query: '{query}'")
    response = await retrieval_chain.ainvoke({"input": query})
    answer = response["answer"]
    print("Received answer from RAG chain.")
    return answer


if __name__ == '__main__':
    pass 