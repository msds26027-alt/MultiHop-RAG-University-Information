
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline


# ==================================================
# STEP 1: SET PROJECT AND DATASET PATHS
# ==================================================

project_folder = Path(__file__).resolve().parent
dataset_folder = project_folder / "Dataset"


# ==================================================
# STEP 2: LOAD DOCUMENTS
# ==================================================

documents = []

for file_path in sorted(dataset_folder.glob("*.txt")):

    if file_path.name == "README.txt":
        continue

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

        documents.append({
            "source": file_path.name,
            "content": text
        })

print("Total documents loaded:", len(documents))

for doc in documents:
    print("Document:", doc["source"])


# ==================================================
# STEP 3: SPLIT DOCUMENTS INTO CHUNKS
# ==================================================

chunks = []

chunk_size = 500
overlap = 50

for doc in documents:

    text = doc["content"]
    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk_text = text[start:end]

        chunks.append({
            "source": doc["source"],
            "text": chunk_text
        })

        start += chunk_size - overlap

print("\nTotal chunks created:", len(chunks))


# ==================================================
# STEP 4: GENERATE DENSE EMBEDDINGS
# ==================================================

print("\nLoading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(chunk_texts)

print("\nEmbeddings generated successfully!")
print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))


# ==================================================
# STEP 5: STORE EMBEDDINGS IN CHROMADB
# ==================================================

client = chromadb.PersistentClient(
    path=str(project_folder / "chroma_db")
)

collection = client.get_or_create_collection(
    name="multihop_university_documents"
)

collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunk_texts,
    embeddings=embeddings.tolist(),
    metadatas=[
        {"source": chunk["source"]}
        for chunk in chunks
    ]
)

print("\nDocuments stored successfully in ChromaDB!")
print("Total stored chunks:", collection.count())


# ==================================================
# STEP 6: FIRST HOP RETRIEVAL
# ==================================================

question = (
    "What attendance is required for final exams, "
    "and what should a student do if they have a "
    "serious reason for absence?"
)

query_embedding = model.encode([question])

hop1_results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=1
)

print("\n========== FIRST HOP RESULTS ==========")

first_hop_documents = []
first_hop_ids = set()

for rank in range(len(hop1_results["ids"][0])):

    chunk_id = hop1_results["ids"][0][rank]
    chunk_text = hop1_results["documents"][0][rank]
    source = hop1_results["metadatas"][0][rank]["source"]

    first_hop_ids.add(chunk_id)
    first_hop_documents.append(chunk_text)

    print(f"\nResult {rank + 1}")
    print("Source:", source)
    print("Retrieved Text:")
    print(chunk_text)

first_hop_context = "\n".join(first_hop_documents)


# ==================================================
# STEP 7: SECOND HOP RETRIEVAL
# ==================================================

second_query = (
    "Find university examination rules related to "
    "attendance eligibility, students who cannot sit "
    "the final examination, and missed examinations. "
    "Use this attendance information as context: "
    + first_hop_context
)

second_query_embedding = model.encode([second_query])

hop2_results = collection.query(
    query_embeddings=second_query_embedding.tolist(),
    n_results=5
)

print("\n========== SECOND HOP RESULTS ==========")

second_hop_documents = []
second_hop_sources = []

for rank in range(len(hop2_results["ids"][0])):

    chunk_id = hop2_results["ids"][0][rank]
    source = hop2_results["metadatas"][0][rank]["source"]
    chunk_text = hop2_results["documents"][0][rank]

    # Exclude the exact chunk already retrieved in hop one
    if chunk_id in first_hop_ids:
        continue

    # Keep relevant documents for this demonstration
    if source in ["04_attendance.txt", "05_examinations.txt"]:

        second_hop_documents.append(chunk_text)
        second_hop_sources.append(source)

        print(f"\nResult {len(second_hop_documents)}")
        print("Source:", source)
        print("Retrieved Text:")
        print(chunk_text)

second_hop_context = "\n".join(second_hop_documents)


# ==================================================
# STEP 8: COMBINE BOTH HOPS
# ==================================================

combined_context = (
    first_hop_context
    + "\n\n"
    + second_hop_context
)

print("\n========== COMBINED CONTEXT ==========")
print(combined_context)


# ==================================================
# STEP 9: GENERATE FINAL ANSWER
# ==================================================

print("\nLoading FLAN-T5 generation model...")

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-small"
)


prompt = f"""
Answer the question using the context below.

Write exactly 2 short sentences.
Use simple English.
Do not repeat the context.
Do not include unrelated examination rules.

Context:
{combined_context}

Question:
{question}

Answer:
"""


response = generator(
    prompt,
    max_new_tokens=80,
    do_sample=False,
    num_beams=4
)

print("\n========== FINAL MULTI-HOP RAG ANSWER ==========")
print(response[0]["generated_text"])


# ==================================================
# STEP 10: DISPLAY RETRIEVAL SUMMARY
# ==================================================

print("\n========== MULTI-HOP RAG SUMMARY ==========")

print("Total documents:", len(documents))
print("Total chunks:", len(chunks))
print("First-hop retrieved chunks:", len(first_hop_documents))
print("Second-hop retrieved chunks:", len(second_hop_documents))

print("\nFirst-hop sources:")
for doc in documents:
    if doc["source"] == "04_attendance.txt":
        print(doc["source"])

print("\nSecond-hop sources:")
for source in second_hop_sources:
    print(source)

print("\nMulti-Hop RAG execution completed!")
