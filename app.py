from hashlib import sha256
import gradio as gr
from Agents import AgentWorkflow
from ChromaDb import DocumentProcessor, HybridRetriver

def get_file_hashes(uploaded_files: list)-> frozenset:
    file_hashes = set()
    for file in uploaded_files:
        with open(file.name, "rb") as f:
            file_hashes.add(sha256(f.read()).hexdigest())
            
    return frozenset(file_hashes)
processor = DocumentProcessor()
hybrid_retriver = HybridRetriver()
workflow = AgentWorkflow()

css = """
.markdown-box {
    border: 1px solid #444;
    border-radius: 8px;
    padding: 12px;
    background-color: #27272a;
    min-height:350px;
    max-height: 350px;
    overflow-y: auto;
}
"""
with gr.Blocks(title="DocAgent") as demo:
    
    gr.Markdown("# DocAgent ✨", elem_classes="title")
    
    session_state = gr.State({
        "file_hashes": frozenset(),
        "retriver": None
    })
    with gr.Row():
        with gr.Column():
            gr.Markdown("Hi, I am DocAgent. An open source smart AI agent that only respond based on your documents.")
            with gr.Group():
                gr.Markdown("## Response")
                answer_output = gr.Markdown(elem_classes=["markdown-box"])
            question = gr.Textbox(label="Question",lines=2)
            submit_btn = gr.Button("Submit")
            gr.Markdown("How it works: ")
            gr.Markdown("📤 Upload your document(s), enter your query then hit Submit 📝")
        with gr.Column():
            gr.Markdown("Documents:")
            files = gr.Files(label="Upload files")
            gr.Markdown("⚠️ **Note:** DocAgent only accepts documents in these formats: '.pdf', '.docx', '.txt', '.md'", elem_classes="text")
            verification_output = gr.Textbox(label="Verification output", lines=2)
            relevance_output = gr.Textbox(label="Is the question relevance?")
    

    def process_user_question(question: str, uploaded_files: list, state: dict):
        if not question.strip():
            raise ValueError("Question cannot be empty!")
        if not uploaded_files:
            raise ValueError("No documents uploaded!")
        
        current_hashes = get_file_hashes(uploaded_files)
        
        if state["retriver"] is None or current_hashes !=state["file_hashes"]:
            chunks = processor.process(uploaded_files)
            retriver = hybrid_retriver.build(chunks)
            
            state.update({
                "file_hashes": current_hashes,
                "retriver": retriver
            })
            
        response = workflow.run(question, state["retriver"])
        
        return (
            response.get("draft_answer", ""),
            response.get("verification_report", ""),
            state,
            response.get("is_relevant", "")
        )
        
    submit_btn.click(process_user_question,
                     inputs=[question, files, session_state], 
                     outputs=[answer_output, verification_output, session_state, relevance_output])
demo.launch(server_name="127.0.0.1", server_port=5000, css=css)           
        
        