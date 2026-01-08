import os
from langsmith import Client, evaluate
from llama_index.llms.ollama import Ollama

# Initialize your local Brain 🧠
llm = Ollama(model="mistral", request_timeout=300.0)


def legal_agent(inputs: dict):
    # Safely grab our keys. If 'context' is missing, it will tell us.
    context = inputs.get("context", "Error: Context column not found in dataset")
    question = inputs.get("question", "What is the governing law?")

    prompt = f"Context: {context}\nQuestion: {question}"

    # Mistral generates the answer locally on your M2
    response = llm.complete(prompt)

    return {"output": str(response)}


# Run the test loop
client = Client()
results = evaluate(
    legal_agent,
    data="alnproject",  # Make sure this matches your new name!
    experiment_prefix="mistral-7b-v3-fix"
)