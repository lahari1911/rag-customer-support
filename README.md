# RAG Based Customer Support Assistant

A customer support system that reads PDF documents and answers user questions using Artificial Intelligence. Built with Python, LangGraph, ChromaDB, and Groq LLM.

---

## What This Project Does

Most AI chatbots do not know about your company's specific documents or policies. This project solves that problem.

You give it a PDF file. It reads that PDF, breaks it into small pieces, and stores those pieces in a database. When a user asks a question, the system searches that database, finds the most relevant pieces, and sends them to an AI model to generate a proper answer.

If the system is not confident about the answer, or if the question is too complex like a complaint or refund request, it automatically creates a support ticket and passes it to a human agent. This is called Human in the Loop.

---

## Tools and Technologies Used

- Python 3.12 — the main programming language used to build everything
- LangChain — a framework that connects the PDF loader, the database, and the AI model together
- LangGraph — used to build a step by step workflow where each step has a specific job
- ChromaDB — a local database that stores text as numbers so it can be searched by meaning
- Groq LLM with Llama3 — a free and fast AI model that reads the context and writes the answer
- Sentence Transformers — a free local model that converts text into numbers for storage
- FastAPI — creates a web API so users can send questions and receive answers
- Uvicorn — runs the FastAPI server on your local machine
- PyPDF — reads and extracts text from PDF files
- Python Dotenv — loads settings and API keys from a separate file safely

---

## Project Folder Structure

```
rag_project/
├── app/
│   ├── core/
│   │   ├── config.py                  loads all settings from .env file
│   │   ├── document_processor.py      reads PDF and splits into chunks
│   │   ├── embeddings.py              converts text to numbers
│   │   ├── vector_store.py            saves and searches ChromaDB
│   │   └── retriever.py               finds relevant chunks for a query
│   ├── graph/
│   │   ├── state.py                   defines the data that flows between steps
│   │   ├── nodes.py                   each step in the workflow
│   │   └── workflow.py                connects all steps together
│   ├── hitl/
│   │   └── escalation.py              handles human escalation and tickets
│   └── api/
│       └── routes.py                  defines all API endpoints
├── data/
│   └── knowledge_base/                place your PDF files here
├── main.py                            starts the API server
├── ingest.py                          loads PDF into the database
├── requirements.txt                   all packages needed to run the project
└── .env                               your API keys and settings
```

---

## How the System Works Step by Step

Step 1 — You place a PDF file in the knowledge base folder

Step 2 — You run the ingest script which reads the PDF, splits it into small pieces called chunks, converts each chunk into numbers using the embedding model, and saves everything in ChromaDB

Step 3 — You start the API server

Step 4 — A user sends a question through the API

Step 5 — The LangGraph workflow starts

Step 6 — Node 1 reads the question and decides what type it is. Simple question, complex complaint, or not related to the topic

Step 7 — Node 2 searches ChromaDB for the most relevant chunks using the question

Step 8 — Node 3 checks the confidence score. If the score is low or the question is complex, it decides to escalate

Step 9 — If confidence is good, Node 4 sends the question and the relevant chunks to the Groq AI model and gets an answer

Step 10 — If escalation is needed, Node 5 creates a support ticket with a unique ticket ID and returns an automatic message to the user

Step 11 — Node 6 prepares the final answer and sends it back to the user

---

## How to Run This Project on Your Machine

First make sure Python 3.10 or above is installed on your computer.

Clone the repository or download the files and open the folder in VS Code.

Create a virtual environment and activate it.

```
python -m venv venv
venv\Scripts\activate
```

Install all required packages.

```
pip install -r requirements.txt --prefer-binary
```

Copy the environment file and add your API key.

```
GROQ_API_KEY=your_groq_api_key_here
EMBEDDING_PROVIDER=local
LLM_MODEL=llama3-8b-8192
HITL_MODE=mock
```

Place your PDF file inside the data/knowledge_base folder.

Run the ingestion script to load the PDF into ChromaDB.

```
python ingest.py
```

Start the API server.

```
uvicorn main:app --reload
```

Open your browser and go to this address to see the full API documentation.

```
http://localhost:8000/docs
```

---

## API Endpoints

POST /api/v1/query — send a question and receive an answer

POST /api/v1/ingest — upload a PDF file directly through the API

GET /api/v1/health — check if the system is running properly

GET /api/v1/stats — see how many documents are stored in ChromaDB

DELETE /api/v1/collection — clear all documents from the database

---

## Example Request and Response

Send this request to the query endpoint.

```json
{
  "query": "What is the difference between WHERE and HAVING in SQL?"
}
```

You will receive a response like this.

```json
{
  "answer": "WHERE filters rows before grouping. HAVING filters results after GROUP BY is applied.",
  "intent": "general_query",
  "confidence_score": 0.82,
  "source_pages": ["SQL_Interview_Ready_Answers.pdf (page 1)"],
  "escalated": false,
  "escalation_reason": null
}
```

---

## Human in the Loop Escalation

When the system cannot find a confident answer, or when the question involves something sensitive like a refund or a complaint, the system escalates to a human agent.

It creates a ticket with a unique ID, records the reason for escalation, and returns an automatic message to the user telling them a specialist will respond within 24 hours.

This makes the system safer and more reliable than a simple chatbot that might give wrong answers confidently.

---

## Challenges Faced During Development

Installing ChromaDB on Windows required a separate step because it needs Microsoft C++ build tools. This was solved by using the prefer binary flag during installation.

Switching from OpenAI embeddings to local sentence transformers required clearing the ChromaDB collection and re-ingesting the PDF to avoid dimension mismatch errors.

LangChain package version conflicts were resolved by reinstalling specific compatible versions together.

---

## Future Improvements

Support for multiple PDF files on different topics at the same time

A simple chat interface built with Streamlit so non-technical users can use it without the API documentation page

A feedback system where users can rate answers and the system learns from that feedback

Memory so the system remembers previous questions in the same conversation

---

## About

This project was built as part of a Generative AI internship assignment. The goal was to design and implement a complete RAG system with a graph based workflow and human escalation support.

Built by Lahari Battala
B.Tech Computer Science and Engineering
Annamacharya Institute of Technology and Sciences
