from typing import TypedDict, Annotated, Optional, Literal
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
# Define schema
# ────────────────────────────────────────────────
class Review(TypedDict):
    key_themes: Annotated[list[str], "Key topics"]
    summary: Annotated[str, "Brief summary"]
    sentiment: Annotated[Literal["pos", "neg"], "Sentiment polarity"]
    pros: Annotated[Optional[list[str]], "Positive aspects"]
    cons: Annotated[Optional[list[str]], "Negative aspects"]
    name: Annotated[Optional[str], "Reviewer name"]

# ────────────────────────────────────────────────
# Structured output helper
# ────────────────────────────────────────────────
def with_structured_output(pipe, schema):
    def invoke_with_schema(text: str):
        prompt = f"""
Extract structured review information from the following text.
Return output ONLY as JSON in this format:

{{
  "key_themes": ["string", "string"],
  "summary": "string",
  "sentiment": "pos" or "neg",
  "pros": ["string", "string"],
  "cons": ["string", "string"],
  "name": "string"
}}

Text:
{text}
"""
        response = pipe(
            prompt,
            max_new_tokens=400,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
        )[0]["generated_text"]

        # Extract JSON using regex
        json_match = re.search(r"\{[\s\S]*\}", response)
        if not json_match:
            return {"error": "Failed to find JSON in output", "raw_output": response}

        try:
            parsed = json.loads(json_match.group())
            return parsed
        except json.JSONDecodeError:
            return {"error": "Invalid JSON structure", "raw_output": response}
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
Review by Nitish Singh
"""

result = structured_model(review_text)
print(json.dumps(result, indent=2))
