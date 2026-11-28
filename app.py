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

# ChromaDB uses cosine distance with built-in ONNX all-MiniLM-L6-v2 (<= 1.0 = positive similarity)
MAX_DISTANCE = 1.0
SUPPORTED_TYPES = ["pdf", "txt", "md", "csv", "json", "docx", "pptx", "html", "htm", "log"]

# OpenAI-compatible free-tier providers tried in order before falling back to Gemini
OPENAI_PROVIDERS = [
    ("Groq", "GROQ_API_KEY", "GROQ_MODEL", "https://api.groq.com/openai/v1/chat/completions", "llama-3.1-8b-instant"),
    ("OpenRouter", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "https://openrouter.ai/api/v1/chat/completions", "openrouter/free"),
    ("Cerebras", "CEREBRAS_API_KEY", "CEREBRAS_MODEL", "https://api.cerebras.ai/v1/chat/completions", "llama3.1-8b"),
    ("Mistral", "MISTRAL_API_KEY", "MISTRAL_MODEL", "https://api.mistral.ai/v1/chat/completions", "mistral-small-latest"),
    ("GitHub Models", "GITHUB_TOKEN", "GITHUB_MODEL", "https://models.github.ai/inference/chat/completions", "openai/gpt-4o-mini"),
]
DEFAULT_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemma-4-26b-a4b-it",
    "gemini-2.5-flash",
)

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

def split_keys(raw):
    return [k.strip() for k in (raw or "").split(",") if k.strip()]

def build_providers():
    """Return configured (label, call_fn) pairs in fallback priority order."""
    providers = []
    for name, key_env, model_env, url, default_model in OPENAI_PROVIDERS:
        model_name = get_secret(model_env) or default_model
        for key in split_keys(get_secret(key_env)):
            providers.append((
                f"{name} ({model_name})",
                lambda p, u=url, k=key, m=model_name: call_openai_compatible(u, k, m, p),
            ))
    gemini_keys = split_keys(get_secret("GEMINI_API_KEY"))
    custom_gemini = get_secret("GEMINI_MODEL")
    gemini_models = list(dict.fromkeys(([custom_gemini] if custom_gemini else []) + list(DEFAULT_GEMINI_MODELS)))
    for gemini_model in gemini_models:
        for key in gemini_keys:
            providers.append((
                f"Gemini ({gemini_model})",
                lambda p, k=key, m=gemini_model: load_gemini(k).models.generate_content(model=m, contents=p).text,
            ))
    return providers

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

# Load heavy things once, not on every click
@st.cache_resource
def load_gemini(api_key):
    from google import genai

    return genai.Client(api_key=api_key)

@st.cache_resource
def load_chroma():
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    db_path = Path(__file__).resolve().parent / "db"
    chroma = chromadb.PersistentClient(path=str(db_path))
    return chroma.get_or_create_collection(
        "my_docs_onnx",
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )

def call_openai_compatible(url, api_key, model_name, prompt):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "models.github.ai" in url:
        headers["Accept"] = "application/vnd.github+json"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    resp = requests.post(
        url,
        headers=headers,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    try:
        data = resp.json()
    except ValueError as e:
        raise RuntimeError(f"Invalid JSON response (HTTP {resp.status_code}): {resp.text[:150]!r}") from e
    return data["choices"][0]["message"]["content"]

providers = build_providers()
if not providers:
    st.error("No API key found. Add GROQ_API_KEY, OPENROUTER_API_KEY, CEREBRAS_API_KEY, MISTRAL_API_KEY, GITHUB_TOKEN, or GEMINI_API_KEY to .env or Secrets.")
    st.stop()

with st.spinner("Loading embedding model and database..."):
    from pypdf import PdfReader
    import requests

    collection = load_chroma()

def generate_answer(prompt):
    """Try each configured provider in order until one succeeds."""
    errors = []
    for label, call_fn in providers:
        try:
            text = call_fn(prompt)
            if text:
                return text, label
            errors.append(f"{label}: empty response")
        except Exception as e:
            errors.append(f"{label}: {e}")
    raise RuntimeError("All configured API providers failed:\n" + "\n".join(f"- {err}" for err in errors))

def create_chunks(text, chunk_size=1000, overlap=150):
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
    existing = collection.get(where={"doc_key": key}, include=[])
    if existing["ids"]:
        return len(existing["ids"]), None
    chunks, metas, ids = [], [], []
    total_chars = 0
    for location, text in extract_sections(uploaded_file):
        total_chars += len(text.strip())
        for c in create_chunks(text):
            if not c.strip():
                continue
            chunks.append(c)
            metas.append({"location": location, "source": name, "doc_key": key})
            ids.append(f"{key}_{len(ids)}")
    if not chunks:
        return 0, 0
    collection.add(
        documents=chunks,
        metadatas=metas,
        ids=ids,
    )
    return len(chunks), total_chars

uploaded = st.sidebar.file_uploader("Upload a document", type=SUPPORTED_TYPES)
if uploaded:
    err = None
    with st.spinner(f"Reading {uploaded.name}..."):
        try:
            num_chunks, total_chars = index_document(uploaded, st.session_state.session_id)
        except Exception as e:
            num_chunks, total_chars = 0, 0
            err = e
    if num_chunks > 0:
        st.session_state.source = uploaded.name
        st.sidebar.success(f"Ready: {uploaded.name} ({num_chunks} chunks)")
        if total_chars is not None and total_chars < 150:
            st.sidebar.warning("Very little selectable text was found—this PDF may be mostly images/screenshots.")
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
        query_texts=[question],
        n_results=6,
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
            prompt = f"""You are a helpful assistant answering questions about the uploaded document "{st.session_state.source}".
Use the context below to answer the question clearly. You may summarize or infer the title, topic, or problem statement directly from the provided excerpts.
Only say "I don't know based on the provided documents." if the context has no relevant information at all.

Context:
{context}

Question: {question}"""
            try:
                answer, provider_used = generate_answer(prompt)
                locations = list(dict.fromkeys(m["location"] for _, m in good))
                answer += f"\n\n*Sources: {', '.join(locations)} · {provider_used}*"
            except Exception as e:
                answer = f"Error: {e}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})