# Medical RAG Chatbot

A containerized **Retrieval-Augmented Generation (RAG)** medical Q&A chatbot built with **LangChain, Groq, HuggingFace embeddings, FAISS, Flask, Docker, and Jenkins**.

**Live Demo:** [medical-chatbot-a8lx.onrender.com](https://medical-chatbot-a8lx.onrender.com) *(Render free tier — may take ~30–60s to wake on first visit)*

![AI Medical Chatbot Live Preview](./docs/preview.png)

## Highlights

- **RAG Pipeline:** Document ingestion with `pypdf`, dense embeddings via `langchain-huggingface`, similarity retrieval using **FAISS** (`faiss-cpu`), and fast LLM inference through **Groq** (`langchain-groq`).
- **Web API & UI:** Flask + Gunicorn serving chat endpoints and templates inside `app/`.
- **Production-Ready Packaging:** Includes `Dockerfile`, `Jenkinsfile`, `custom_jenkins/`, and `setup.py` for containerized CI/CD deployment.
- **Detailed Guide:** See [FULL_DOCUMENTATION.md](./FULL_DOCUMENTATION.md) for step-by-step setup and deployment notes.

## Tech Stack

- **AI / RAG:** LangChain, Groq, HuggingFace Hub, FAISS, PyPDF
- **Backend:** Python, Flask, Gunicorn, Pydantic
- **DevOps:** Docker, Jenkins

## Quick Start

```bash
git clone https://github.com/jatinmehra07/Medical-ChatBot.git
cd Medical-ChatBot

python -m venv venv
# Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Configure required API keys in a `.env` file (never commit secrets), then run the Flask application from `app/application.py` or build the container:

```bash
docker build -t medical-rag-chatbot .
```

> **Disclaimer:** This project is for educational and demonstration purposes only and does not provide medical advice.
