from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from pathlib import Path

class HybridRetriver:
    def __init__(self):
        self.embed_model = OllamaEmbeddings(model="nomic-embed-text", temperature=0)
        
    def build(self, documents):
        
        chroma = Chroma.from_documents(
            documents=documents,
            embedding=self.embed_model,
            persist_directory=Path.cwd() / "temp",
        )
        
        chroma_retriver = chroma.as_retriever(search_type="mmr", search_kwargs={"k":3, "fetch_k":3})
        bm25_retriver = BM25Retriever.from_documents(documents, k=3)
        
        return EnsembleRetriever(retrievers=[chroma_retriver,bm25_retriver], weights=[0.5,0.5])
    