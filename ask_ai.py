from google import genai

client = genai.Client(api_key="....")

print("AI Assistant ready! Type 'quit' to exit.\n")

while True:
    user_prompt = input("You: ")
    if user_prompt.lower() == "quit":
        break

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
    )
    print(f"\nAI: {response.text}\n")