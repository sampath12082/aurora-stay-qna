
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant parent sections: search the child chunks, then return their parents (deduplicated)
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k * 3)   # over-fetch children, several can share one parent

    chunks, seen = [], set()
    for r in results:
        parent = r.metadata.get("parent", r.page_content)
        if parent in seen:
            continue
        seen.add(parent)
        chunks.append(f"Content:\n{parent}\n\nMetadata:\n{{'source': '{r.metadata['source']}'}}")
        if len(chunks) == k:
            break
    return chunks

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about AuroraStay Hotels guest policies (booking terms, room and property information, refunds and charges, guest conduct and accessibility). You support hotel staff who answer guest queries.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, deadlines, fees, exceptions, or property-specific details.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, times, deadlines, limits, conditions, or property details.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.
    11. If the retrieved information covers several properties, rate plans, or room types, answer only for the one named in the question and use that property's own row or section. Never merge or average values from different properties, and never answer with "X or Y" when one value belongs to the named property.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
