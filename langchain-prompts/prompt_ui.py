import streamlit as st
from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import load_prompt

# -----------------------------
# Streamlit UI
# -----------------------------
st.header("🧠 Research Tool")

# User inputs
paper_input = st.selectbox(
    "📄 Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

style_input = st.selectbox(
    "🎨 Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"]
)

length_input = st.selectbox(
    "📏 Select Explanation Length",
    ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"]
)

# -----------------------------
# Load Prompt Template
# -----------------------------
# Example of `template.json` content:
# {
#   "type": "prompt",
#   "template": "Explain the paper '{paper_input}' in a {style_input} style with a {length_input} explanation."
# }

template = load_prompt("template.json")

prompt = template.invoke({
    "paper_input": paper_input,
    "style_input": style_input,
    "length_input": length_input
})

# -----------------------------
# Load Model (TinyLlama)
# -----------------------------
@st.cache_resource
def load_model():
    generator = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        torch_dtype="auto",
        device_map="auto",  # automatically uses GPU if available
        max_new_tokens=512,
        temperature=0.7
    )
    return HuggingFacePipeline(pipeline=generator)

model = load_model()

# -----------------------------
# Generate Explanation
# -----------------------------
if st.button('Summarize'):
    chain = template | model
    result = chain.invoke({
        'paper_input':paper_input,
        'style_input':style_input,
        'length_input':length_input
    })
    st.write(result)