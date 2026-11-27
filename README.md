# Multi-Hop RAG – University Information Assistant

## 1. Project Overview

This project implements a Multi-Hop Retrieval-Augmented Generation (RAG) system using university information documents.

Unlike Basic RAG, which retrieves information in one retrieval step, Multi-Hop RAG performs multiple retrieval steps to gather information from different documents and combine the retrieved context before generating an answer.

The system uses a fictional university dataset containing 10 text documents.

## 2. Technologies Used

- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- ChromaDB
- Hugging Face Transformers
- FLAN-T5-small

## 3. Project Architecture

The Multi-Hop RAG system follows these steps:

1. Load university text documents.
2. Split documents into smaller chunks.
3. Generate dense embeddings using Sentence Transformers.
4. Store embeddings and documents in ChromaDB.
5. Perform first-hop retrieval to find relevant information.
6. Use the retrieved context to formulate a second-hop query.
7. Retrieve additional information from another document.
8. Combine the retrieved contexts.
9. Generate the final answer using FLAN-T5.

## 4. Project Structure

```text
MultiHop_RAG/
│
├── Dataset/
│   ├── 01_admissions.txt
│   ├── 02_fees.txt
│   ├── 03_scholarships.txt
│   ├── 04_attendance.txt
│   ├── 05_examinations.txt
│   ├── 06_library.txt
│   ├── 07_hostel.txt
│   ├── 08_course_registration.txt
│   ├── 09_grading.txt
│   └── 10_student_support.txt
│
├── multi_hop_rag.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd MultiHop_RAG
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. How to Run

Execute the Python file:

```bash
python multi_hop_rag.py
```

The program loads the dataset, creates embeddings, performs multi-hop retrieval, combines the retrieved information, and generates an answer.

## 7. Example Query

"What attendance is required for final exams, and what should a student do if they have a serious reason for absence?"

### First Hop
Retrieves attendance information from `04_attendance.txt`.

### Second Hop
Retrieves additional examination information from `05_examinations.txt`.

### Final Generation
Combines both retrieved contexts and passes them to FLAN-T5 to generate an answer.

## 8. Key Features

- Multi-hop dense retrieval
- Document chunking with overlap
- Sentence Transformer embeddings
- Persistent ChromaDB vector storage
- Context combination
- FLAN-T5 answer generation

## 9. Note

This project uses a fictional university dataset for educational and demonstration purposes. Its policies are not official university regulations.

The second-hop retrieval currently uses a source filter for the attendance and examination documents in the demonstration query. It is a learning implementation rather than a fully general-purpose multi-hop retrieval planner.
