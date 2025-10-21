from pydantic import BaseModel, Field
from typing import Optional, Literal, List
from transformers import pipeline
import json
import re
import torch

# ────────────────────────────────────────────────
# Load TinyLlama locally
# ────────────────────────────────────────────────
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

device = 0 if torch.cuda.is_available() else -1
print(f"Device set to use {'GPU' if device == 0 else 'CPU'}")

pipe = pipeline(
    "text-generation",
    model=model_id,
    tokenizer=model_id,
    device=device,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

# ────────────────────────────────────────────────
# Define Pydantic schema
# ────────────────────────────────────────────────
class Review(BaseModel):
    key_themes: List[str] = Field(..., description="Key topics discussed in the review")
    summary: str = Field(..., description="Brief summary of the review")
    sentiment: Literal["pos", "neg"] = Field(..., description="Sentiment polarity of the review")
    pros: Optional[List[str]] = Field(default=None, description="List of positive aspects")
    cons: Optional[List[str]] = Field(default=None, description="List of negative aspects")
    name: Optional[str] = Field(default=None, description="Name of the reviewer")

# ────────────────────────────────────────────────
# Structured output helper
# ────────────────────────────────────────────────
def with_structured_output(pipe, schema):
    def invoke_with_schema(text: str):
        prompt = f"""
You are a JSON-only generator.
Read the review below and output a JSON object that matches EXACTLY this schema:

{{
  "key_themes": ["string", "string"],
  "summary": "string",
  "sentiment": "pos" or "neg",
  "pros": ["string", "string"],
  "cons": ["string", "string"],
  "name": "string"
}}

Do not include any explanations or extra text — output ONLY valid JSON.

Review text:
{text}
"""
        response = pipe(
            prompt,
            max_new_tokens=400,
            temperature=0.2,
            top_p=0.9,
            do_sample=False,
        )[0]["generated_text"]

        # 🔍 Find the JSON substring
        json_match = re.search(r"\{[\s\S]*\}", response)
        if not json_match:
            return {"error": "No valid JSON found", "raw_output": response}

        json_str = json_match.group().strip()

        # 🧹 Clean up any trailing commas or malformed parts
        json_str = re.sub(r",\s*}", "}", json_str)
        json_str = re.sub(r",\s*]", "]", json_str)

        try:
            parsed = json.loads(json_str)
            validated = schema(**parsed)
            return validated  # ✅ Return model, not dict
        except Exception as e:
            return {"error": f"JSON validation failed: {str(e)}", "raw_output": json_str}

    return invoke_with_schema

# ────────────────────────────────────────────────
# Use structured model
# ────────────────────────────────────────────────
structured_model = with_structured_output(pipe, Review)

review_text = """I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! 
The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos.
The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.
The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often.
The 200MP camera is stunning! However, it’s a bit heavy and comes with too many pre-installed apps.
Review by Afzal
"""

result = structured_model(review_text)

if isinstance(result, Review):
    print("✅ Structured Output:")
    print(result.model_dump_json(indent=2))
    print("\nReviewer Name:", result.name)
else:
    print("❌ Error:", result["error"])
    print("\nRaw Output:\n", result["raw_output"])
