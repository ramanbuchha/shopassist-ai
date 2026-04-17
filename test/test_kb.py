import json

with open("../data/kb_docs.json", "r", encoding="utf-8") as f:    docs = json.load(f)

print("Total documents:", len(docs))
print("\nFirst topic:", docs[0]["topic"])
print("\nFirst document preview:")
print(docs[0]["text"][:200] + "...")