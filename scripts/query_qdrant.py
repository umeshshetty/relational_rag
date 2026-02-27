import sys
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings, ChatOllama
from qdrant_client import QdrantClient
from langchain_core.prompts import ChatPromptTemplate

def query_sales_data(question):
    collection_name = "sales_transactions"
    
    client = QdrantClient("http://localhost:6333")
    embeddings = OllamaEmbeddings(model="llama3.2:latest")
    
    # Initialize the LangChain Qdrant wrapper for easier retriever usage
    vectorstore = QdrantVectorStore(
        client=client, 
        collection_name=collection_name, 
        embedding=embeddings,
        content_payload_key="text"
    )
    
    # Retrieve top 15 most similar transactions
    retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    docs = retriever.invoke(question)
    
    if not docs:
        return "No matches found in the database.", ""
        
    context_text = ""
    for i, doc in enumerate(docs):
        context_text += f"- {doc.page_content}\n"
        
    llm = ChatOllama(model="llama3.2:latest", temperature=0)
    
    prompt = ChatPromptTemplate.from_template(
        "You are an AI assistant answering questions about a store's sales transactions. "
        "Use the following retrieved transactions to answer the user's question.\n"
        "If the answer is not contained in the context, say 'I don't have enough information to answer that based on the provided sample data.'\n\n"
        "Context Transactions:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
    
    chain = prompt | llm
    
    response = chain.invoke({
        "context": context_text,
        "question": question
    })
    
    return response.content, context_text

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query_qdrant.py 'Your question here'")
        sys.exit(1)
        
    user_query = sys.argv[1]
    ans, ctx = query_sales_data(user_query)
    
    print("\n--- CONTEXT RETRIEVED ---")
    print(ctx)
    print("\n--- FINAL ANSWER ---")
    print(ans)
