from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# -----------------------------
# Load open-source model
# -----------------------------
generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device_map="auto",
    torch_dtype="auto",
    max_new_tokens=256,
    temperature=0.7
)

model = HuggingFacePipeline(pipeline=generator)

# -----------------------------
# Messages setup
# -----------------------------
system_prompt = "You are a helpful AI assistant."
messages = [
    SystemMessage(content=system_prompt),
    HumanMessage(content="Tell me about LangChain.")
]

# Build context text
context = "\n".join([
    f"User: {m.content}" if isinstance(m, HumanMessage)
    else f"AI: {m.content}" if isinstance(m, AIMessage)
    else ""
    for m in messages
])
prompt = f"{system_prompt}\n{context}\nAI:"

# Generate model response
result = model.invoke(prompt)

# Clean up output
cleaned_result = result.strip()
if cleaned_result.lower().startswith("ai:"):
    cleaned_result = cleaned_result[3:].strip()
if cleaned_result.lower().startswith("system:"):
    cleaned_result = cleaned_result[8:].strip()

# Store AI message
messages.append(AIMessage(content=cleaned_result))

# Display clean messages
for m in messages:
    role = "User" if isinstance(m, HumanMessage) else "AI" if isinstance(m, AIMessage) else "System"
    print(f"{role}: {m.content}")
