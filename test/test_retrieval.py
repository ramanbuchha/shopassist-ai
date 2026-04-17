import json
import chromadb
from sentence_transformers import SentenceTransformer

# Load knowledge base
with open("../data/kb_docs.json", "r", encoding="utf-8") as f:
    docs = json.load(f)

# Load embedding model
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Prepare data
documents = [doc["text"] for doc in docs]
ids = [doc["id"] for doc in docs]
metadatas = [{"topic": doc["topic"]} for doc in docs]

# Create embeddings
print("Creating embeddings...")
embeddings = embedder.encode(documents).tolist()

# Create in-memory ChromaDB
print("Creating ChromaDB collection...")
client = chromadb.Client()
collection = client.create_collection(name="shopassist_kb")

collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=ids,
    metadatas=metadatas
)

# Test query
query = "Can I return a product after delivery?"
print("\nTest query:", query)

query_embedding = embedder.encode([query]).tolist()[0]

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

print("\nTop retrieved results:")
for i in range(len(results["ids"][0])):
    print(f"\nResult {i+1}")
    print("ID:", results["ids"][0][i])
    print("Topic:", results["metadatas"][0][i]["topic"])
    print("Preview:", results["documents"][0][i][:200] + "...")