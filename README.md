# PDF Q&A Copilot

A beginner-friendly AI application that lets you upload PDF documents and ask questions about their contents using Retrieval-Augmented Generation (RAG).

> **Project Status:** Initial project skeleton — built milestone by milestone.

---

## Tech Stack

- **Language:** Python 3.10+
- **Frontend:** [Streamlit](https://streamlit.io/)
- **PDF Text Extraction:** [PyMuPDF](https://pymupdf.readthedocs.io/) (`fitz`)
- **Document Processing & Retrieval:** [LangChain](https://www.langchain.com/)
- **Vector Storage:** [ChromaDB](https://www.trychroma.com/)
- **Answer Generation:** LLM API (configurable via `.env`)

---

## Project Structure

```text
pdf-qa-copilot/
├── app.py                 # Streamlit frontend entry point
├── src/
│   ├── __init__.py        # Makes src/ a Python package
│   ├── config.py          # Environment variables and app settings
│   ├── pdf_processor.py   # PDF text extraction and text chunking
│   ├── vector_store.py    # Embedding creation, ChromaDB storage, and retrieval
│   └── llm_chain.py       # Prompt formatting and LLM answer generation
├── data/
│   ├── uploads/           # Temporary uploaded PDFs (ignored by Git)
│   └── chroma_db/         # Local ChromaDB persistence (ignored by Git)
├── tests/                 # Unit and integration tests
├── .env.example           # Template for API keys and configuration
├── .gitignore             # Excludes secrets, virtualenvs, and local data
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## Getting Started

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows
```

### 2. Install Dependencies

Open `requirements.txt` and uncomment the LLM provider package you want to use (e.g., `langchain-openai` or `langchain-google-genai`), then install:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your API key:

```bash
cp .env.example .env
```

> **Security Note:** `.env` is listed in `.gitignore` so your API keys will never be committed to Git.

### 4. Run the Application

```bash
streamlit run app.py
```
