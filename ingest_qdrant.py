import os
import pandas as pd
from langchain_community.document_loaders import DataFrameLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

def process_and_ingest_data():
    csv_path = "/Users/ushetty/Documents/rag_test/CustomerSales_20250219.csv"
    collection_name = "sales_transactions"
    
    print(f"Loading data from {csv_path}...")
    # Load just 1000 rows as per our plan to keep it viable
    df = pd.read_csv(csv_path, nrows=1000)
    
    print("Formatting rows as text...")
    # Convert each row into a descriptive text string
    documents = []
    for _, row in df.iterrows():
        # Create a semantic description for the vector database
        text_desc = (
            f"On {row.get('Order_date')}, user {row.get('email_id')} "
            f"purchased {row.get('quantity')} units of '{row.get('description')}' "
            f"(SKU: {row.get('sku')}, Brand: {row.get('Brand')}) "
            f"for a total of {row.get('total')} {row.get('currency')}. "
            f"Category: {row.get('H1')} > {row.get('H2')} > {row.get('H3')}."
        )
        
        # Keep the raw data as payload/metadata
        metadata = row.to_dict()
        
        doc = Document(page_content=text_desc, metadata=metadata)
        documents.append(doc)

    print(f"Generated {len(documents)} text documents.")
    
    print("Initializing Ollama Embeddings...")
    embeddings = OllamaEmbeddings(model="llama3.2:latest")
    
    print("Connecting to local Qdrant...")
    client = QdrantClient("http://localhost:6333")
    
    # We need to know the vector size of llama3.2 embeddings (usually 3072 for llama3 series, but let's check dynamically)
    print("Calculating embedding size...")
    sample_emb = embeddings.embed_query("test")
    vector_size = len(sample_emb)
    print(f"Ollama llama3.2 Embedding Size: {vector_size}")

    # Recreate collection
    print(f"Setting up Qdrant collection: {collection_name}")
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
        
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    
    # Batch embed and upload
    print("Embedding and uploading to Qdrant... This might take a few minutes depending on your Mac's speed.")
    batch_size = 50
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        texts = [doc.page_content for doc in batch]
        metadatas = [doc.metadata for doc in batch]
        
        print(f"Processing batch {i//batch_size + 1}/{len(documents)//batch_size + (1 if len(documents)%batch_size else 0)}...")
        # Get vectors from Ollama
        vectors = embeddings.embed_documents(texts)
        
        # Create Qdrant points
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"text": texts[j], **metadatas[j]}
            )
            for j, vector in enumerate(vectors)
        ]
        
        # Upload
        client.upsert(
            collection_name=collection_name,
            points=points
        )
        
    print(f"Successfully ingested {len(documents)} records into Qdrant!")

if __name__ == "__main__":
    process_and_ingest_data()
