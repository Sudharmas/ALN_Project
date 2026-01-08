# src/hybrid_rag.py
import os
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever

load_dotenv()


def run_hybrid_rag():
    print("🚀 Initializing Hybrid Search Engine...")

    # 1. Setup Local Brains (M2 Optimized)
    Settings.llm = Ollama(model="mistral", request_timeout=300.0)
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 2. Load the Vector Index
    storage_context = StorageContext.from_defaults(persist_dir="data/storage")
    index = load_index_from_storage(storage_context)

    # 3. Create the specialized retrievers
    # Vector Retriever (Dense/Semantic)
    vector_retriever = index.as_retriever(similarity_top_k=5)

    # BM25 Retriever (Sparse/Keyword)
    # We build this from the existing docstore in your index
    bm25_retriever = BM25Retriever.from_defaults(
        docstore=index.docstore,
        similarity_top_k=5
    )

    # 4. The Fusion Core (Hybrid)
    # This combines both lists and re-ranks them
    hybrid_retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        similarity_top_k=5,
        num_queries=1,  # Set to 1 to skip expensive query generation for now
        mode="reciprocal_rerank",
        use_async=True
    )

    # 5. Create Query Engine
    query_engine = RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        llm=Settings.llm
    )


    # 6. Test with a specific legal reference
    question = "According to the CUAD documents, what are the specific 'Limitation of Liability' terms?"
    print(f"\n❓ Asking: {question}\n")

    response = query_engine.query(question)
    print("🗣️  Hybrid Agent Response:\n", response)


if __name__ == "__main__":
    run_hybrid_rag()