import os
import pickle
import tempfile
from pathlib import Path
from hashlib import sha256
from datetime import datetime
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter


class DocumentProcessor:
    def __init__(self):
        self.converter = DocumentConverter()
        self.cache_dir = Path.cwd() / "temp" / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def is_valid(self, documents: list):
        try:
            documents_size = (sum(os.path.getsize(doc) for doc in documents))/ 2**20
            
        except TypeError:
            documents_size = 0
            for doc in documents:
                doc.file.seek(0, 2)
                size = doc.file.tell()
                documents_size += size
                doc.file.seek(0)
            documents_size /= 2**20
            
        if documents_size > 200:
            raise ValueError(f"Error! Total size exceeds {200}Mb limit! Document size: {documents_size}")
        
    def generate_hash(self, content):
        if isinstance(content, str):
            content = content.encode("utf-8")
        return sha256(content).hexdigest()
        
    def process(self, files)-> list:
        
        self.is_valid(files)
        all_chunks = []
        seen_chunks = set()
        
        for file in files:
            
            if not file.name.endswith((".pdf", ".md", ".docx", ".txt")):
                raise ValueError(f"Error! Unsupported file format {file.name}")
            try:   
                with open(file, "rb") as fh:
                    cache_hash = self.generate_hash(fh.read())
                cache_path = self.cache_dir / f"{cache_hash}.pkl"
                
                if cache_path.exists():
                    with open(cache_path, "rb") as f:
                        data = pickle.load(f)
                        chunks = data["chunks"]
                else:
                    markdown = self.converter.convert(file).document.export_to_markdown()
                    headers=[
                        ("#", "h1"),
                        ("##", "h2"),
                        ("###", "h3"),
                    ]
                    
                    splitter = MarkdownHeaderTextSplitter(headers)
                    chunks = splitter.split_text(markdown)
                    with open(cache_path, "wb") as f:
                        pickle.dump({
                            "timestamp": datetime.now().timestamp(),
                            "chunks": chunks
                        }, f)
                        
                for chunk in chunks:
                    chunk_hash = self.generate_hash(chunk.page_content)
                    
                    if chunk_hash not in seen_chunks:
                        all_chunks.append(chunk)
                        seen_chunks.add(chunk_hash)
            except(Exception) as e:
                raise RuntimeError(f"An unexpected error happened! {e}")
        return all_chunks


    def process_from_api(self, files) -> list:
        self.is_valid(files)

        all_chunks = []
        seen_chunks = set()

        for file in files:

            if not file.filename.endswith((".pdf", ".md", ".docx", ".txt")):
                raise ValueError(f"Unsupported file format {file.filename}")

            try:
                # Save UploadFile to temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
                    content = file.file.read()
                    tmp.write(content)
                    tmp_path = Path(tmp.name)

                file.file.seek(0)

                cache_hash = self.generate_hash(content)
                cache_path = self.cache_dir / f"{cache_hash}.pkl"

                if cache_path.exists():
                    with open(cache_path, "rb") as f:
                        data = pickle.load(f)
                        chunks = data["chunks"]
                else:
                    markdown = self.converter.convert(tmp_path).document.export_to_markdown()

                    headers = [
                        ("#", "h1"),
                        ("##", "h2"),
                        ("###", "h3"),
                    ]

                    splitter = MarkdownHeaderTextSplitter(headers)
                    chunks = splitter.split_text(markdown)

                    with open(cache_path, "wb") as f:
                        pickle.dump({
                            "timestamp": datetime.now().timestamp(),
                            "chunks": chunks
                        }, f)

                # Cleanup temp file
                tmp_path.unlink(missing_ok=True)

                for chunk in chunks:
                    chunk_hash = self.generate_hash(chunk.page_content)
                    if chunk_hash not in seen_chunks:
                        all_chunks.append(chunk)
                        seen_chunks.add(chunk_hash)

            except Exception as e:
                raise RuntimeError(f"Unexpected error: {e}")

        return all_chunks