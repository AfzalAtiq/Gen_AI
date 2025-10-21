from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# -----------------------------
# Load open-source model
# -----------------------------
generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # You can replace with another Hugging Face model
    device_map="auto",
    torch_dtype="auto",
    max_new_tokens=256,
    temperature=0.7
)

# Wrap for LangChain
model = HuggingFacePipeline(pipeline=generator)

# -----------------------------
# Chat history
# -----------------------------
system_prompt = "You are a helpful AI assistant."
chat_history = []

# -----------------------------
# Chat loop
# -----------------------------
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["exit", "quit"]:
        print("\n--- Chat Ended ---\n")
        break

    # Add user message
    chat_history.append(HumanMessage(content=user_input))

    # Build a simple dialogue context (no System: prefixes in prompt)
    context = "\n".join([
        f"User: {m.content}" if isinstance(m, HumanMessage)
        else f"AI: {m.content}"
        for m in chat_history
    ])
    prompt = f"{system_prompt}\n{context}\nAI:"

    # Generate response
    result = model.invoke(prompt)

    # Clean up AI output (remove extra role prefixes)
    cleaned_response = result.strip()
    if cleaned_response.lower().startswith("ai:"):
        cleaned_response = cleaned_response[3:].strip()
    if cleaned_response.lower().startswith("system:"):
        cleaned_response = cleaned_response[8:].strip()

    # Add response
    chat_history.append(AIMessage(content=cleaned_response))

    # Display clean response
    print(f"AI: {cleaned_response}")

# -----------------------------
# Print final User ↔ AI history
# -----------------------------
print("--- Chat History (User ↔ AI) ---")
for m in chat_history:
    if isinstance(m, HumanMessage):
        print(f"User: {m.content}")
    elif isinstance(m, AIMessage):
        print(f"AI: {m.content}")
