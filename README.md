# KhmerGov Civil Service Prep AI

A Khmer-language RAG assistant for learning about Cambodian public administration and civil service.

## Project Overview

**KhmerGov Civil Service Prep AI** is a Khmer-language learning assistant focused on Cambodian public administration and civil service.

Users can ask questions in Khmer, and the system searches a controlled collection of Khmer documents for relevant information. It then generates an answer grounded in the retrieved evidence and displays supporting sources with relevance scores.

## Main Features

- Khmer-language question answering
- Document-based answer generation
- Semantic search using multilingual embeddings
- Hybrid dense and lexical retrieval
- Retrieval result reranking
- Supporting source display
- Relevance score display
- Graceful failure for unrelated questions
- Persistent vector database
- Streamlit chat interface

## Knowledge Base

The current knowledge base contains:

- 20 UTF-8 Khmer TXT documents
- 434 indexed text chunks
- Cambodian public administration and civil service topics
- Metadata such as title, topic, keywords, language, and source

TXT documents were selected because they provide cleaner and more consistent Khmer text than text extracted from PDF documents.

## System Workflow

```text
User Question in Khmer
        ↓
Question Embedding
        ↓
ChromaDB Vector Search
        ↓
Hybrid Retrieval
        ↓
Reranking
        ↓
Relevant Document Context
        ↓
DeepSeek Language Model
        ↓
Khmer Answer + Sources + Scores
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Embedding model | `intfloat/multilingual-e5-small` |
| Vector database | ChromaDB |
| Dense retrieval | Multilingual E5 embeddings |
| Lexical retrieval | Khmer character-based BM25 |
| Reranking | Hybrid relevance scoring |
| Language model | DeepSeek-compatible LLM |
| Document format | UTF-8 Khmer TXT |
| Environment configuration | python-dotenv |

## Design Decisions

### UTF-8 TXT Documents

TXT documents were selected because they provide clean and consistent Khmer text.

PDF extraction may produce:

- Broken Khmer words
- Incorrect spacing
- Missing characters
- Mixed page content
- Weak chunk boundaries

Using TXT documents improves text processing, chunking, embedding generation, and retrieval quality.

### Multilingual E5 Small

`intfloat/multilingual-e5-small` was selected because it:

- Supports multilingual semantic search
- Can process Khmer text
- Is lightweight enough for local development
- Produces 384-dimensional embeddings
- Is designed for query-to-passage retrieval

The E5 input format uses:

```text
query: user question
passage: document chunk
```

### ChromaDB

ChromaDB was selected because it:

- Provides persistent vector storage
- Supports similarity search
- Stores document metadata
- Is simple to integrate with Python
- Does not require a separate database server

### Hybrid Retrieval

The system combines semantic and lexical retrieval.

Dense semantic retrieval helps identify meaning, while lexical retrieval helps match exact Khmer terms, phrases, and spelling patterns.

Hybrid retrieval improves matching for:

- Different Khmer wording
- Paraphrased questions
- Exact government terms
- Khmer spacing differences
- Related concepts with different vocabulary

### DeepSeek

DeepSeek is used to generate clear Khmer answers from retrieved document context.

The model is instructed to:

- Answer only from retrieved evidence
- Respond clearly in Khmer
- Avoid unsupported information
- Return a no-information message when evidence is insufficient

### Streamlit

Streamlit was selected because it:

- Supports rapid interface development
- Integrates easily with Python
- Provides interactive chat components
- Is suitable for project demonstrations
- Supports source and score displays

## Graceful Failure

KhmerGov Civil Service Prep AI does not guess when the document collection does not contain enough supporting information.

For an unrelated or unsupported question, the system returns:

```text
រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។
```

This behavior helps reduce hallucination and prevents unrelated documents from being shown as valid evidence.

## Evaluation

Detailed evaluation methods, test queries, and results are available in [evaluation/EVALUATION.md](evaluation/EVALUATION.md).


## Installation

## Setup and Run

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd KhmerGov-Civil-Service-Prep-AI
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file based on `.env.example` and add your DeepSeek API configuration.

Do not upload the `.env` file because it contains private credentials.

### 5. Index the documents

```bash
python ingest.py
```

### 6. Run the application

```bash
streamlit run app.py
```

## Project Structure


```text
KhmerGov-Civil-Service-Prep-AI/
│
├── data/
│   └── documents/
│       └── Khmer TXT knowledge documents
│
├── evaluation/
│   ├── EVALUATION.md
│   └── assets/
│       └── Test case screenshots
│
├── src/
│   ├── __init__.py
│   ├── chunker.py
│   ├── config.py
│   ├── conversation_agent.py
│   ├── embedding_service.py
│   ├── llm_service.py
│   ├── prompts.py
│   ├── retriever.py
│   └── vector_store.py
│
├── .env.example
├── .gitignore
├── app.py
├── ingest.py
├── README.md
└── requirements.txt
```


## Limitations

- The system answers only from the indexed document collection.
- Some Khmer paraphrases may produce weaker retrieval results.
- Answer quality depends on document quality and completeness.
- Retrieval scores represent similarity, not guaranteed factual correctness.
- The system is intended for learning and does not provide official legal advice.
- Users should verify important information through official Cambodian institutions and documents.

## Reflection

Through this project, I learned:

- How document retrieval and language-model generation work together
- How multilingual embeddings support Khmer semantic search
- How document quality affects retrieval performance
- How chunk size and overlap affect retrieved context
- How hybrid retrieval improves Khmer information matching
- How vector databases store and search document embeddings
- Why source transparency is important for trustworthy AI
- Why a RAG system should fail safely instead of generating unsupported answers

## Future Improvements

Future improvements may include:

- Adding more verified Cambodian government documents
- Expanding the knowledge base
- Improving Khmer query understanding
- Improving paraphrase handling
- Adding a stronger reranking model
- Adding topic filters
- Adding user feedback for answer quality
- Creating a larger evaluation dataset
- Deploying the application online

## Disclaimer

KhmerGov Civil Service Prep AI is an educational AI assistant.

The system does not replace official Cambodian laws, regulations, government announcements, or professional legal advice. Users should verify important information through official government institutions and official documents.

## Author

**Name:** Navy Him 
**Project:** AI Agent Final Project  
**Repository:** https://github.com/navyhim/KhmerGov-Civil-Service-Prep-AI.git