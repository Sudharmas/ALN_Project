# src/langsmithdata.py
import os
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage, Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
from llama_index.llms.ollama import Ollama
# 1. Load Secrets
load_dotenv()  # This reads your .env file


def test_generation():
    print("🤖 Initializing the Agentic Brain...")

    # 2. Setup the LLM (The "Analyst")
    # We use the API so your M2 doesn't have to do the heavy lifting
    llm = Ollama(model="mistral:7b",request_timeout=300.0)

    # 3. Re-initialize the Memory (Must match ingest_data.py!)
    print("⚙️  Loading Embedding Model...")
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Update global settings
    Settings.llm = llm
    Settings.embed_model = embed_model

    # 4. Load the Index
    print("📂 Loading Index from storage...")
    storage_context = StorageContext.from_defaults(persist_dir="data/storage")
    index = load_index_from_storage(storage_context)

    # 5. Create the Query Engine
    # This automatically does: Retrieval -> Prompting -> Generation
    query_engine = index.as_query_engine(similarity_top_k=3)

    # 6. Ask the Question
    question = "What are the specific obligations regarding 'Confidential Information'?"
    print(f"\n❓ Asking: {question}\n")

    response = query_engine.query(question)

    print("🗣️  Agent Response:\n")
    print(response)


if __name__ == "__main__":
    test_generation()