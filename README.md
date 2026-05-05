# 📄 Smart Document Q&A Chatbot

> **An intelligent document Q&A system powered by LLMs, LangChain, and FAISS vector search.**
>
> Upload PDF or TXT documents and get accurate, context-aware answers — no hallucination, only document-grounded responses.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?style=for-the-badge&logo=openai&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-0467DF?style=for-the-badge)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📤 **Document Upload** | Upload PDF or TXT files for analysis |
| 🧹 **Smart Preprocessing** | Automatic text cleaning and intelligent chunking with overlap |
| 🧮 **Vector Embeddings** | Convert text into semantic embeddings using OpenAI's ada-002 model |
| 🔍 **Semantic Search** | FAISS-powered similarity search for context retrieval |
| 🤖 **LLM-Powered Answers** | GPT-3.5-Turbo generates accurate, context-grounded responses |
| 🚫 **Anti-Hallucination** | Strict prompt engineering ensures answers come only from the document |
| 💬 **Chat History** | Full conversation history with exportable summary |
| 📑 **Source Highlighting** | View exact document chunks used to generate each answer |
| 🎛️ **Adjustable Settings** | Control Top-K retrieval, prompt style, and more |
| 🎨 **Premium UI** | Polished, modern interface with gradient styling and micro-animations |

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit (Python web framework)
- **LLM Framework**: LangChain
- **Language Model**: OpenAI GPT-3.5-Turbo
- **Embeddings**: OpenAI text-embedding-ada-002
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **PDF Processing**: PyPDF2
- **Data Handling**: Pandas

---

## 📁 Folder Structure

```
smart-doc-qa/
│── app.py                    # Main Streamlit application
│── requirements.txt          # Python dependencies
│── .env.example              # Environment variable template
│── .gitignore                # Git ignore rules
│── README.md                 # Project documentation (this file)
│
├── src/
│   ├── data_loader.py        # PDF/TXT text extraction
│   ├── preprocessing.py      # Text cleaning & chunking
│   ├── embeddings.py         # OpenAI embeddings & FAISS store
│   ├── retriever.py          # Semantic search & retrieval
│   └── llm_handler.py        # LLM integration & prompt engineering
│
├── assets/
│   └── screenshots/          # App screenshots for documentation
│
└── sample_data/
    └── sample.pdf            # Sample document for testing
```

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- An OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/smart-doc-qa.git
cd smart-doc-qa
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Set Up Environment Variables

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-actual-key-here
```

---

## ▶️ How to Run

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 📖 Usage Guide

1. **Enter API Key** — Paste your OpenAI API key in the sidebar (or set it in `.env`).
2. **Upload Document** — Click "Browse files" in the sidebar and select a PDF or TXT file.
3. **Wait for Processing** — The app extracts text, creates chunks, and builds embeddings.
4. **Ask Questions** — Type your question in the chat input at the bottom.
5. **View Answers** — Get context-grounded answers with optional source chunk display.
6. **Adjust Settings** — Modify Top-K, enable structured analysis mode, toggle source display.

---

## 🧪 Sample Queries & Expected Outputs

After uploading the sample document (`sample_data/sample.pdf`), try these:

| Query | Expected Output |
|-------|----------------|
| "What is artificial intelligence?" | Context-grounded definition from the document |
| "Explain machine learning" | Explanation drawn from relevant document sections |
| "What are neural networks?" | Answer citing the document's discussion of neural networks |
| "Who is the president of Mars?" | "❌ Answer not found in the uploaded document." |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Streamlit UI                         │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────┐ │
│  │ Upload   │  │ Chat Input   │  │ Answer Display    │ │
│  └────┬─────┘  └──────┬───────┘  └─────────▲─────────┘ │
│       │               │                     │           │
├───────┼───────────────┼─────────────────────┼───────────┤
│       ▼               ▼                     │           │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┴────────┐ │
│  │  Data    │  │  Retriever   │  │  LLM Handler      │ │
│  │  Loader  │  │  (FAISS)     │──│  (OpenAI GPT)     │ │
│  └────┬─────┘  └──────▲───────┘  └───────────────────┘ │
│       │               │                                  │
│       ▼               │                                  │
│  ┌──────────┐  ┌──────┴───────┐                         │
│  │  Preproc │  │  Embeddings  │                         │
│  │  (Clean  │──│  (OpenAI +   │                         │
│  │  +Chunk) │  │   FAISS)     │                         │
│  └──────────┘  └──────────────┘                         │
└─────────────────────────────────────────────────────────┘
```

---

## 🔮 Future Improvements

- [ ] **Multi-document support** — Upload and query across multiple documents simultaneously
- [ ] **Conversational memory** — Chain follow-up questions with context from previous Q&As
- [ ] **Authentication** — User login system with personal document libraries
- [ ] **OCR support** — Extract text from scanned/image-based PDFs using Tesseract
- [ ] **Model selection** — Switch between GPT-3.5, GPT-4, and local models (Ollama)
- [ ] **Export functionality** — Download chat history as PDF or Markdown
- [ ] **Document comparison** — Compare and contrast information across documents
- [ ] **Caching** — Cache embeddings to avoid re-processing the same document

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## ⭐ Acknowledgments

- [Streamlit](https://streamlit.io/) — For the beautiful web framework
- [LangChain](https://www.langchain.com/) — For the LLM orchestration framework
- [OpenAI](https://openai.com/) — For the language models and embeddings
- [FAISS](https://github.com/facebookresearch/faiss) — For the vector similarity search

---

<p align="center">
  Built with ❤️ for smart document analysis
</p>
