from agent import ask

result = ask("What is your return policy?", thread_id="t1")

print("\nANSWER:\n")
print(result["answer"])

print("\nROUTE:", result["route"])
print("FAITHFULNESS:", result["faithfulness"])
print("SOURCES:", result["sources"])