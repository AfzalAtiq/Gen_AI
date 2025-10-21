from typing import Optional, Literal, List
from pydantic import BaseModel, Field
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# ────────────────────────────────────────────────
# Load TinyLlama model from Hugging Face Inference API
# ────────────────────────────────────────────────
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    temperature=0.3,
    max_new_tokens=300,
)

model = ChatHuggingFace(llm=llm)

# ────────────────────────────────────────────────
# Define schema using Pydantic
# ────────────────────────────────────────────────
class Review(BaseModel):
    key_themes: List[str] = Field(description="List of key themes discussed in the review")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["pos", "neg"] = Field(description="Sentiment polarity of the review")
    pros: Optional[List[str]] = Field(default=None, description="List of pros mentioned")
    cons: Optional[List[str]] = Field(default=None, description="List of cons mentioned")
    name: Optional[str] = Field(default=None, description="Name of the reviewer")

# ────────────────────────────────────────────────
# Structured output model (JSON schema extraction)
# ────────────────────────────────────────────────
try:
    structured_model = model.with_structured_output(Review)
except NotImplementedError:
    raise RuntimeError(
        "❌ This model does not support structured output via function calling. "
        "Try using a larger model such as 'mistralai/Mistral-7B-Instruct-v0.2' instead."
    )

# ────────────────────────────────────────────────
# Example review input
# ────────────────────────────────────────────────
review_text = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! 
The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos.
The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.
The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often.
The 200MP camera is stunning! However, it’s a bit heavy and comes with too many pre-installed apps.
Review by Nitish Singh
"""

# ────────────────────────────────────────────────
# Invoke and print result
# ────────────────────────────────────────────────
try:
    result = structured_model.invoke(review_text)
    print("✅ Structured Output:")
    print(result.model_dump_json(indent=2))
except Exception as e:
    print("❌ Error during structured output generation:", e)
