# 🤖 DocAgent: AI-Powered Multi-Agent RAG System
### 🚀 A Free, Open-Source System for Intelligent, Local Document Querying with Fact Verification

![Alt Text](./images/DocAgent.png)

## 📌 The Problem: LLM Hallucinations in Document Analysis

While powerful Large Language Models (LLMs) like ChatGPT and Gemini have revolutionized general knowledge retrieval, challenges arise when answering questions constrained to specific, user-provided documents.

When a standard LLM cannot find a direct answer within a given text, "hallucination" frequently occurs—plausible-sounding but incorrect information is fabricated based on general training data. This unreliability renders generic models unsuitable for critical tasks where accurate information extraction from proprietary data is required.

## 💡 The Solution: DocAgent

**DocAgent** is a completely free, open-source, and local Agentic Retrieval-Augmented Generation (RAG) system designed to prioritize accuracy and mitigate hallucinations.

![Alt Text](./images/mermid_diagram.png)

Instead of relying on a single generation pass, a sophisticated multi-agent workflow is employed using **LangGraph**. The system is engineered not just to retrieve text, but to verify relevance, research the answer, and cross-check the output against the source documents before presentation to the user. If the requisite information is absent, the user is informed rather than being presented with a fabricated answer.

## 🛠️ Technical Architecture & Stack

A powerful stack of modern, open-source AI tools is leveraged to ensure completely local execution and high-quality results.

### Key Components

* **Orchestration (LangChain & LangGraph):**
The core logic is constructed upon a stateful graph using LangGraph. As illustrated in the workflow architecture, specialized agents are utilized:
  * **Relevance Checker:** The validity of the user's query against retrieved documents is assessed before processing continues.
   * **Researcher Agent:** An initial draft answer is synthesized from relevant document chunks.
   * **Verification Agent:** Acting as a critic, the draft answer is compared against source documents to ensure factual accuracy. If discrepancies are found, the process loops back to the research phase.


* **Local Models (Ollama):**
  * **LLM:** **Llama 3.2** is used via Ollama for agent reasoning and text generation.
  * **Embeddings:** **nomic-embed-text** is utilized to generate high-quality vector embeddings locally.


* **Hybrid Retrieval:**
To ensure optimal context retrieval, a Hybrid Retrieval strategy is implemented, combining two distinct methods:
  * **BM25:** Utilized for keyword-based retrieval to identify exact term matches.
  * **MMR (Maximal Marginal Relevance):** Employed for semantic retrieval to locate conceptually similar information while maintaining result diversity.


* **Vector Database:**
**ChromaDB** is employed as the local vector store for efficient indexing and searching of document embeddings.
* **Document Processing & Caching (Docling):**
**Docling** is utilized for reading and chunking source documents. It was selected for its superior capability in understanding document layout and handling complex PDF structures.
  * **Smart Caching:** To optimize performance, a robust caching system is implemented. SHA-256 hashing is applied to input files to detect content that has already been processed. Previously parsed chunks are stored locally (via pickle) and retrieved instantly for repeated uploads, eliminating redundant processing overhead.

* A **Gradio** interface is included to facilitate easy document uploading and querying.

## 🎯 Why Use DocAgent Instead of Standard LLMs?

While tools like ChatGPT, Gemini, or DeepSeek are powerful, they are general-purpose engines. **DocAgent** is purpose-built for accurate, verifiable, and secure document analysis.

| Feature | ❌ Standard LLMs (ChatGPT/DeepSeek) | ✅ DocAgent |
| :--- | :---: | :---: |
| **Privacy & Security** | Data often leaves your device | **100% Local & Offline** |
| **Document Retrieval** | Limited or Hallucination-prone | **Accurate RAG w/ Hybrid Search** |
| **Fact Verification** | None (One-shot generation) | **Multi-Agent Verification Loop** |
| **Relevance Checks** | Answers even if irrelevant | **Filters Out-of-Scope Queries** |
| **Citations** | Often generic or missing | **Grounded in Uploaded Data** |
| **Parsing Quality** | Struggles with complex PDFs | **Smart Chunking via Docling** |
| **Cost** | Subscription fees for advanced models | **Free & Open Source** |

🚀 **DocAgent is built for accuracy-first workflows where data privacy and factual correctness are non-negotiable.**



## 📦 Getting Started

The following steps are required to set up DocAgent locally.

### Prerequisites

* Python 3.10 or higher
* [Ollama](https://ollama.com/) must be installed and running locally.

### 1. Clone the Repository

```bash
git clone https://github.com/hasibullahmohmand/DocAgent.git
cd DocAgent
```

### 2. Set up the Environment

The use of a virtual environment is highly recommended for dependency management.

```bash
# Create virtual environment
python -m venv venv
```
Activate virtual environment
```bash
# On Windows(Powershell):
venv\Scripts\Activate.ps1
```
```bash
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

The required Python packages defined in `requirements.txt` must be installed.

```bash
pip install -r requirements.txt
```

### 4. Pull Ollama Models

With Ollama running, the necessary models must be pulled:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 5. Run the Application

The Gradio interface can be launched via the terminal:

```bash
python app.py
```
The web UI can then be accessed in a browser at the local address provided (typically `http://127.0.0.1:5000`).

## 🖥️ Usage Guide
- Upload one or more documents (PDF, DOCX, TXT, Markdown).

- Enter a question related to the document.

- Click "Submit" – DocAgent retrieves, analyzes, and verifies the response.

- Review the answer & verification report for confidence.

- If the question is out of scope, DocAgent will inform you instead of fabricating an answer.