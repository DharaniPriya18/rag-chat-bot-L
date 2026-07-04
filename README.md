# LangChain RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built using **LangChain**, **Groq**, **FAISS**, **Ollama Embeddings**, and **Streamlit**. The application retrieves relevant information from LangChain documentation and generates context-aware responses using the Llama 3.1 model.

## Features

- Retrieval-Augmented Generation (RAG)
- Semantic search using FAISS Vector Store
- Ollama Embeddings (`nomic-embed-text`)
- Groq Llama 3.1-8B-Instant LLM
- Interactive Streamlit interface
- Displays retrieved document chunks for answer verification
- Fast similarity search with FAISS

## Tech Stack

- Python
- Streamlit
- LangChain
- Groq API
- Ollama
- FAISS
- BeautifulSoup
- python-dotenv

## Project Structure

```
langchain-project/
│── app.py
│── requirements.txt
│── README.md
│── .gitignore
└── .env
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 4. Install the required packages

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download Ollama from:

https://ollama.com/download

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Ensure the Ollama server is running before starting the application.

### 6. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

## Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```
http://localhost:8501
```

## How It Works

1. Loads LangChain documentation from the web.
2. Splits the documents into smaller overlapping chunks.
3. Converts each chunk into embeddings using Ollama.
4. Stores embeddings in a FAISS vector database.
5. Retrieves the most relevant chunks based on the user's query.
6. Sends the retrieved context to Groq's Llama 3.1 model.
7. Displays the generated answer along with the retrieved document chunks.

## Example

**Question**

```
What is LangSmith?
```

**Answer**

The chatbot retrieves the most relevant documentation and generates a response based only on the retrieved context.

## Requirements

- Python 3.10+
- Ollama
- Groq API Key
- Internet connection

## Future Improvements

- Support multiple websites
- Upload and query PDF documents
- Chat history using memory
- Source citation with links
- Hybrid search (keyword + semantic)
- Conversation memory
- Persistent FAISS index

## License

This project is licensed under the MIT License.

---

If you found this project helpful, consider giving it a ⭐ on GitHub.
