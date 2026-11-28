import io
import os
import re
import uuid
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

import streamlit as st

# ChromaDB uses cosine distance (typically ~0.3-0.6 for relevant Gemini embedding matches)
MAX_DISTANCE = 0.7
EMBED_MODEL = "gemini-embedding-001"
SUPPORTED_TYPES = ["pdf", "txt", "md", "csv", "json", "docx", "pptx", "html", "htm", "log"]

st.set_page_config(page_title="Chat with your Documents")
st.title("Chat with your Documents")

def get_secret(name):
    val = os.environ.get(name)
    if val:
        return val
    try:
        return st.secrets.get(name)
    except Exception:
        return None

app_password = get_secret("APP_PASSWORD")
if app_password and not st.session_state.get("authenticated"):
    pwd = st.text_input("Enter password to continue", type="password")
    if pwd != app_password:
        if pwd:
            st.error("Incorrect password.")
        st.stop()
    st.session_state.authenticated = True

api_key = get_secret("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to .env locally or to your cloud Secrets.")
    st.stop()
os.environ["GEMINI_API_KEY"] = api_key

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

# Load heavy things once, not on every click
@st.cache_resource
def load_gemini():
    from google import genai

    return genai.Client()

@st.cache_resource
def load_chroma():
    import chromadb

    db_path = Path(__file__).resolve().parent / "db"
    chroma = chromadb.PersistentClient(path=str(db_path))
    return chroma.get_or_create_collection(
        "my_docs_gemini",
        metadata={"hnsw:space": "cosine"},
    )

with st.spinner("Connecting to Gemini and database..."):
    from pypdf import PdfReader

    gemini = load_gemini()
    collection = load_chroma()

def embed_texts(texts, batch_size=50):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = gemini.models.embed_content(model=EMBED_MODEL, contents=batch)
        vectors.extend(e.values for e in resp.embeddings)
    return vectors

def create_chunks(text, chunk_size=500, overlap=50):
    return [text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size - overlap)]

def doc_key(name, session_id):
    return f"{session_id}::{name}"

class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._parts = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag.lower() in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag.lower() in ("script", "style"):
            self._skip = False
        elif tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)

    def get_text(self):
        return re.sub(r"\n{3,}", "\n\n", "".join(self._parts)).strip()

def decode_text(raw_bytes):
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")

def extract_xml_paragraphs(xml_bytes, para_tag, text_tag):
    root = ET.fromstring(xml_bytes)
    paragraphs = []
    for para in root.iter():
        if para.tag.endswith(para_tag):
            runs = [el.text for el in para.iter() if el.tag.endswith(text_tag) and el.text]
            if runs:
                paragraphs.append("".join(runs))
    return "\n".join(paragraphs)

def extract_sections(uploaded_file):
    ext = Path(uploaded_file.name).suffix.lower()
    raw = uploaded_file.getvalue()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        return [(f"Page {i}", page.extract_text() or "")
                for i, page in enumerate(reader.pages, start=1)]

    if ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xml_bytes = zf.read("word/document.xml")
        return [("Document", extract_xml_paragraphs(xml_bytes, "}p", "}t"))]

    if ext == ".pptx":
        sections = []
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            slides = [n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
            slides.sort(key=lambda n: int(re.search(r"(\d+)", n).group(1)))
            for i, slide_name in enumerate(slides, start=1):
                sections.append((f"Slide {i}", extract_xml_paragraphs(zf.read(slide_name), "}p", "}t")))
        return sections

    text = decode_text(raw)
    if ext in (".html", ".htm"):
        parser = _HTMLTextExtractor()
        parser.feed(text)
        text = parser.get_text()
    return [("Document", text)]

def index_document(uploaded_file, session_id):
    name = uploaded_file.name
    key = doc_key(name, session_id)
    # Skip if this document was already indexed in this session
    if collection.get(where={"doc_key": key}, limit=1)["ids"]:
        return True
    chunks, metas, ids = [], [], []
    for location, text in extract_sections(uploaded_file):
        for c in create_chunks(text):
            if not c.strip():
                continue
            chunks.append(c)
            metas.append({"location": location, "source": name, "doc_key": key})
            ids.append(f"{key}_{len(ids)}")
    if not chunks:
        return False
    collection.add(
        documents=chunks,
        embeddings=embed_texts(chunks),
        metadatas=metas,
        ids=ids,
    )
    return True

uploaded = st.sidebar.file_uploader("Upload a document", type=SUPPORTED_TYPES)
if uploaded:
    err = None
    with st.spinner(f"Reading {uploaded.name}..."):
        try:
            ok = index_document(uploaded, st.session_state.session_id)
        except Exception as e:
            ok = False
            err = e
    if ok:
        st.session_state.source = uploaded.name
        st.sidebar.success(f"Ready: {uploaded.name}")
    elif err:
        st.sidebar.error(f"Failed to read {uploaded.name}: {err}")
    else:
        st.sidebar.error("No readable text found in this document.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask a question about your document")

if question:
    if "source" not in st.session_state:
        st.warning("Upload a document first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    results = collection.query(
        query_embeddings=embed_texts([question]),
        n_results=5,
        where={"doc_key": doc_key(st.session_state.source, st.session_state.session_id)},
    )
    good = [(d, m) for d, m, dist in zip(results["documents"][0],
                                         results["metadatas"][0],
                                         results["distances"][0])
            if dist <= MAX_DISTANCE]

    with st.chat_message("assistant"):
        if not good:
            answer = "I couldn't find anything relevant in the document."
        else:
            context = "\n\n".join(f"[{m['location']}]\n{d}" for d, m in good)
            prompt = f"""Answer the question using ONLY the context below.
If the context does not contain the answer, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""
            try:
                answer = gemini.models.generate_content(
                    model="gemini-2.5-flash", contents=prompt).text
                locations = list(dict.fromkeys(m["location"] for _, m in good))
                answer += f"\n\n*Sources: {', '.join(locations)}*"
            except Exception as e:
                answer = f"Error: {e}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})