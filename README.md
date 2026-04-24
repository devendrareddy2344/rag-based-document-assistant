# 🔍 RAG Document Q&A Bot

### Overview
This project is an end-to-end **Retrieval-Augmented Generation (RAG)** system designed to provide intelligent, grounded answers based on a private document corpus. The bot enables users to upload PDF, TXT, or DOCX files and perform natural language queries that receive citations and relevance-scored context snippets, all while running entirely locally for maximum privacy.

---

## 🛠 2. Tech Stack
The following libraries and tools are used in this project:

| Category | Tool / Library | Version | Purpose |
|----------|----------------|---------|---------|
| **Backend** | `fastapi` | `0.111.1` | High-performance REST API |
| | `uvicorn` | `0.30.3` | ASGI server for production-ready deployment |
| | `python-multipart` | `0.0.9` | Efficient multipart file upload handling |
| **Frontend** | `streamlit` | `1.36.0` | Interactive web interface with real-time stats |
| | `requests` | `2.32.3` | Synchronous HTTP communication between UI and API |
| **RAG Engine** | `sentence-transformers` | `3.0.1` | Local HuggingFace embedding inference |
| | `faiss-cpu` | `1.8.0` | High-speed vector similarity search and persistence |
| | `openai` | `1.57.0` | Client for Ollama's OpenAI-compatible API |
| **LLM Runner** | `Ollama` | `Latest` | Local inference engine for Mistral/Llama models |
| **Parsing** | `PyMuPDF` | `1.24.5` | Precise text extraction from PDFs |
| | `python-docx` | `1.1.2` | Structured text extraction from DOCX files |
| **Utilities** | `torch` | `2.3.1` | Deep learning backend for embeddings (CPU mode) |
| | `numpy` | `1.26.4` | Vector and numerical operations |
| | `python-dotenv` | `1.0.1` | Environment-based configuration management |
| | `rich` | `13.7.1` | Enhanced CLI logging and observability |

---

## 🏗 3. Architecture Overview
The system follows a standard RAG pattern split into two distinct pipelines: **Ingestion** and **Retrieval/Generation**.

```mermaid
graph TD
    subgraph "1. Ingestion Pipeline"
    A[Documents PDF/TXT/DOCX] --> B[Text Extraction]
    B --> C[Recursive Chunking]
    C --> D[HuggingFace Embedder]
    D --> E[FAISS Vector Index]
    E --> F[(Local Storage)]
    end

    subgraph "2. Q&A Pipeline"
    G[User Question] --> H[Query Embedding]
    H --> I[Vector Similarity Search]
    F -.-> I
    I --> J[Context Ranking]
    J --> K[Grounded LLM Prompt]
    K --> L[Local Ollama Generation]
    L --> M[Answer + Citations]
    end
```

---

## ✂️ 4. Chunking Strategy
**Strategy:** Recursive Character Text Splitting with Semantic Overlap.

**Implementation:** We utilize a hierarchical separator list (`"\n\n"`, `"\n"`, `". "`, `" "`, `""`) to split text. This ensures that the system first attempts to split by paragraphs, then sentences, and finally words, keeping related ideas together.

**Why this strategy?**
- **Context Preservation:** By using a **600-character chunk size** with a **120-character overlap (20%)**, we ensure that semantic meaning is not lost at the boundaries of chunks.
- **Consistency:** It prevents "half-sentence" problems common in fixed-size chunking, which can significantly degrade the quality of retrieved context.

---

## 🧠 5. Embedding Model & Vector Database

### Embedding Model: `sentence-transformers/all-MiniLM-L6-v2`
- **Choice:** We chose this model because it offers a perfect balance between performance and speed on local hardware. 
- **Reason:** It is a 384-dimensional model that fits comfortably in RAM (approx. 80MB) and performs high-quality semantic mapping without requiring a GPU.

### Vector Database: FAISS (`faiss-cpu`)
- **Choice:** FAISS (Facebook AI Similarity Search) is used for the vector index.
- **Reason:** Unlike many modern vector DBs, FAISS is extremely lightweight and does not require complex C++ build tools on Windows. It allows for ultra-fast "Flat" inner-product searches, which equates to exact cosine similarity when vectors are normalized.

---

## ⚙️ 6. Setup Instructions

### Prerequisites
1. **Python 3.11+** installed.
2. **Ollama** installed from [ollama.com](https://ollama.com/).
3. Pull the required model: `ollama pull mistral`.

### Step-by-Step Installation
1. **Clone the Repo:**
   ```bash
   git clone https://github.com/YourUsername/ai-internship-assignment.git
   cd ai-internship-assignment
   ```

2. **Create Virtual Environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # macOS/Linux
   .venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Data:**
   (Optional) Run the script to generate a sample knowledge document:
   ```bash
   python create_pdf_doc.py
   ```

5. **Run the Application:**
   Start both the Backend (FastAPI) and Frontend (Streamlit) with one command:
   ```bash
   python run.py
   ```

---

## 🔑 7. Environment Variables
Create a `.env` file in the root directory. You can copy the template from `.env.example`.

| Variable | Requirement | Description |
|----------|-------------|-------------|
| `OLLAMA_MODEL` | Optional | Defaults to `mistral:latest`. Set this if using `llama3.2`. |
| `OLLAMA_BASE_URL` | Optional | Defaults to `http://localhost:11434/v1`. |
| `EMBEDDING_MODEL` | Optional | Defaults to `all-MiniLM-L6-v2`. |
| `DATA_DIR` | Optional | Path to the folder where documents are stored. |

**Example `.env`:**
```env
OLLAMA_MODEL=mistral:latest
OLLAMA_BASE_URL=http://localhost:11434/v1
DATA_DIR=./data
```

---

## 💡 8. Example Queries

1.  **"What is the difference between supervised and unsupervised learning?"**
    *   *Expected Answer:* Explanation of labeled vs. unlabeled data using the ML document.
2.  **"How does blockchain prevent data tampering?"**
    *   *Expected Answer:* Detailed explanation of hash-linking and decentralized validation.
3.  **"What are the health risks of long-term space travel?"**
    *   *Expected Answer:* Mentions of muscle atrophy, bone density loss, and radiation exposure.
4.  **"What are the best practices for defending against phishing?"**
    *   *Expected Answer:* Mentions of 2FA, employee training, and email filtering.
5.  **"Explain Shor's algorithm in the context of quantum computing."**
    *   *Expected Answer:* Description of how it can factor large integers to break RSA encryption.

---

## ⚠️ 9. Known Limitations

- **Cold-Start Delay:** The first query may take 60–90 seconds while the embedding model is loaded into memory and Ollama "wakes up" the LLM.
- **Hardware Dependency:** Since generation is local, answer speed depends entirely on the host's CPU/RAM. If generation is slow, we recommend using a smaller model like `llama3.2:latest`.
- **Stateless Chat:** The current version does not support multi-turn conversation memory; each query is processed independently.
- **Table Support:** The PDF parser (PyMuPDF) extracts raw text; complex tables with merged cells may lose their structure during ingestion.
