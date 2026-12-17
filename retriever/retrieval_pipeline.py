from langchain_core.tools import tool
from ingestion_pipeline.ingestion import vectorstore

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

def get_retriever():
    """Return the retriever for the FarmFresh chatbot LangGraph workflow."""
    return retriever    

def retrieve_documents(query: str) -> list[dict]:
    """Retrieve relevant documents for a given query using the retriever."""
    docs = retriever.invoke(query)
    return [{"content": doc.page_content, "metadata": doc.metadata} for doc in docs]

@tool
def generate_response_from_documents(query: str) -> str:
    """
    Search the FarmFresh knowledge base for information about
    agriculture, crop cultivation, fertilizers, soil health,
    irrigation, pests, plant diseases, gardening practices,
    and FarmFresh customer support policies.

    Use this tool whenever a user asks a factual question that
    requires information from FarmFresh's knowledge base.

    Trigger this tool for questions about:
    - Organic fertilizers, compost, manure, and plant nutrition.
    - Tomato cultivation, watering, mulching, and transplanting.
    - Soil testing, soil pH, and nutrient management.
    - Agricultural pests, diseases, and prevention.
    - Container gardening and crop maintenance.
    - Fertilizer and pesticide safety.
    - FarmFresh delivery, returns, damaged orders, and support policies.

    Also use this tool when the user asks follow-up questions
    that depend on information retrieved earlier.

    Search using the user's complete question and relevant context
    so that the retrieved documents answer the actual intent.

    Return relevant document content along with document IDs and
    metadata when available.

    If the knowledge base does not contain sufficient information,
    return that no relevant information was found. Never invent
    information or application rates.

    Do not use this tool for greetings, casual conversation,
    arithmetic, or unrelated general questions.
    """
    docs = retrieve_documents(query)
    if not docs:
        return "No relevant documents found."
    
    # Combine the content of the retrieved documents into a single string
    combined_content = "\n\n".join(doc["content"] for doc in docs)
    
    response = f"Query: {query}\n\nRelevant Documents:\n{combined_content}. Give a concise answer to the query based on the above documents."
    return response