from Agents import AgentWorkflow, OutputStructure
from ChromaDb import DocumentProcessor, HybridRetriver
from fastapi import FastAPI, UploadFile, File
from typing import List
from pydantic import BaseModel
import uvicorn

app = FastAPI()

processor = DocumentProcessor()
hybrid_retriver = HybridRetriver()
workflow = AgentWorkflow()

class Output(BaseModel):
    draft_answer: str
    verification_report: OutputStructure
    is_relevant: bool

@app.post("/DocAgent", response_model=Output)
def process_user_question(question: str, uploaded_files: List[UploadFile]=File(...)):
    if not question.strip():
        raise ValueError("Question cannot be empty!")
    if not uploaded_files:
        raise ValueError("No documents uploaded!")
    
    chunks = processor.process_from_api(uploaded_files)
    retriver = hybrid_retriver.build(chunks)
    response = workflow.run(question, retriver)
    
    return Output(
        draft_answer=response["draft_answer"],
        verification_report=response["verification_report"],
        is_relevant=response["is_relevant"]
    )
    
if __name__ == "__main__":
    uvicorn.run(app)