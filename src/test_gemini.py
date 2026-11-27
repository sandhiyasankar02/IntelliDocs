from gemini_answer import generate_answer

print("Welcome to IntelliDocs!")

question = input("\nAsk a question about your PDFs: ")

answer = generate_answer(question)

print("\nIntelliDocs Answer:\n")
print(answer)