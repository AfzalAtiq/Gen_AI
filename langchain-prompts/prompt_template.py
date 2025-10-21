from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

# -----------------------------
# Choose an open-source model
# -----------------------------
# (pick one based on your resources)
# model_name = "google/gemma-2b-it"              # light, runs on CPU
# model_name = "HuggingFaceH4/zephyr-7b-beta"    # high-quality chat model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  

# -----------------------------
# Load the model using Transformers
# -----------------------------
generator = pipeline(
    "text-generation",
    model=model_name,
    device_map="auto",       # automatically picks GPU if available
    torch_dtype="auto",
    max_new_tokens=256,
    temperature=0.7
)

# Wrap for LangChain compatibility
model = HuggingFacePipeline(pipeline=generator)

# -----------------------------
# Create and fill the prompt template
# -----------------------------
template2 = PromptTemplate(
    template="Greet this person in 5 languages. The name of the person is {name}.",
    input_variables=["name"]
)

prompt = template2.invoke({"name": "Nitish"})

# -----------------------------
# Generate and print the result
# -----------------------------
result = model.invoke(prompt)
print(result)
