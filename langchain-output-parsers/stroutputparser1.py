from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFacePipeline

# ────────────────────────────────────────────────
# Load the TinyLlama model locally
# ────────────────────────────────────────────────
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

# Create a text-generation pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=200,
    temperature=0.3,
)

# Wrap the pipeline for LangChain
llm = HuggingFacePipeline(pipeline=pipe)

# ────────────────────────────────────────────────
# Define Prompts
# ────────────────────────────────────────────────
template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

template2 = PromptTemplate(
    template='Write a 5-line summary on the following text:\n{text}',
    input_variables=['text']
)

parser = StrOutputParser()

# ────────────────────────────────────────────────
# Create Chain
# ────────────────────────────────────────────────
chain = template1 | llm | parser | template2 | llm | parser

# ────────────────────────────────────────────────
# Run Chain
# ────────────────────────────────────────────────
result = chain.invoke({'topic': 'black hole'})

print("\nFinal Output:\n")
print(result)
