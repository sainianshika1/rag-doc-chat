from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

# pyrefly: ignore[missing-import]
from pypdf import PdfReader
def create_chunks(text, chunk_size=500, overlap=50):

    chunks = []

    for i in range(0, len(text), chunk_size - overlap):

        chunk = text[i:i + chunk_size]

        chunks.append(chunk)

    return chunks

reader = PdfReader("document.pdf")   # put a PDF in your RAG folder

chunks = []
metadatas = []

for page_num, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    page_chunks = create_chunks(page_text)

    for c in page_chunks:
        chunks.append(c)
        metadatas.append({"page": page_num})

from sentence_transformers import SentenceTransformer
import chromadb

# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")



# 3. Create a database and a collection
client = chromadb.PersistentClient(path="./db")
collection = client.get_or_create_collection("my_docs_with_pages")

# 4. Store chunks + their vectors
if collection.count() == 0:

    print("Creating embeddings...")

    embeddings = model.encode(chunks).tolist()

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    print("Stored", collection.count(), "chunks")

else:
    print("Loaded existing database with", collection.count(), "chunks")
from google import genai

gemini_client = genai.Client()  # reads GEMINI_API_KEY from the environment

while True:
    question = input("\nAsk a question (or type 'quit'): ").strip()

    if question.lower() in ("quit", "exit"):
        break
    if not question:
        continue

    q_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=q_embedding,
        n_results=3
    )

    documents = results["documents"][0]
    retrieved_metadatas = results["metadatas"][0]

    for doc, meta in zip(documents, retrieved_metadatas):
        print(f"\n[Page {meta['page']}]")
        print(doc)

    context = "\n\n".join(
        f"[Page {meta['page']}]\n{doc}"
    for doc, meta in zip(documents, retrieved_metadatas)
)

    prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""

    try:
        response = gemini_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        print("\n=== ANSWER ===")
        print(response.text)
        pages = sorted({
        meta["page"]
    for meta in retrieved_metadatas
    })
        print("\nSources: pages", pages)
    except Exception as e:
        print("Error:", e)