# src/ingest_data.py
import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def ingest_documents():
    print("🚀 Starting Ingestion Pipeline...")

    # 1. Configure the "Brain" (Settings)
    # Use a local embedding model that runs fast on M2 (no API costs!)
    # Source:
    print("⚙️  Loading Embedding Model (all-MiniLM-L6-v2)...")
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Configure Semantic Chunking
    # Source: "Recursive Character Text Splitting... 1000 tokens... 200 overlap"
    Settings.text_splitter = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=200
    )

    # 2. Load Data
    # We use the built-in reader for now.
    # If we hit complex columns later, we can swap this for 'Unstructured'.
    input_dir = "data/raw_contracts"
    print(f"📂 Loading PDFs from {input_dir}...")

    reader = SimpleDirectoryReader(
        input_dir=input_dir,
        recursive=True,
        required_exts=[".pdf"]
    )
    documents = reader.load_data()
    print(f"✅ Loaded {len(documents)} raw document pages.")

    # 3. Create & Persist Index
    # This automatically runs the chunking and embedding
    print("🧠 Building Vector Index (this might take a moment on M2)...")
    index = VectorStoreIndex.from_documents(documents, show_progress=True)

    # Save to disk so we don't have to rebuild it every time
    persist_dir = "data/storage"
    index.storage_context.persist(persist_dir=persist_dir)
    print(f"💾 Index saved to {persist_dir}!")


if __name__ == "__main__":
    ingest_documents()