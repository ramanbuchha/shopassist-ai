from agent import ask

thread_id = "user-001"

print("\n--- TEST 1: MEMORY ---")
r1 = ask("My name is Raman", thread_id=thread_id)
print("Q1 Answer:", r1["answer"])
print("Q1 Route:", r1["route"])

r2 = ask("What is my name?", thread_id=thread_id)
print("\nQ2 Answer:", r2["answer"])
print("Q2 Route:", r2["route"])

print("\n--- TEST 2: TOOL ---")
r3 = ask("What is the current date and time?", thread_id="tool-test")
print("Q3 Answer:", r3["answer"])
print("Q3 Route:", r3["route"])
print("Q3 Tool Result:", r3["tool_result"])