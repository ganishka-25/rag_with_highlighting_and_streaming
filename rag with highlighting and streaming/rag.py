from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Generator, Optional, Iterable
import re
import hashlib
import html
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
import ollama

# Paths and defaults
DATA_DIR = Path("./data")
INDEX_ROOT = Path("./storage/faiss")
DATA_DIR.mkdir(parents=True, exist_ok=True)
INDEX_ROOT.mkdir(parents=True, exist_ok=True)
DEFAULT_INDEX_NAME = "index"

def load_pdf_pages(file_path: str) -> List[Document]:
    loader = PyPDFLoader(file_path)
    return loader.load()

def _normalize_newlines(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return text

def _clean_text(text: str) -> str:
    import unicodedata
    s = text or ""
    # Normalize unicode (smart quotes, ligatures)
    s = unicodedata.normalize("NFKC", s)

    s = (s
         .replace("\u00A0", " ")   # space
         .replace("\u00AD", "")    # soft hyphen
         .replace("\u2010", "-")   # hyphen
         .replace("\u2011", "-")   # non-breaking hyphen
         .replace("\u2012", "-")
         .replace("\u2013", "-")
         .replace("\u2014", "-")
         .replace("\u2018", "'").replace("\u2019", "'")
         .replace("\u201C", '"').replace("\u201D", '"')
    )

    # Remove page-break control chars that sometimes leak
    s = s.replace("\x0c", "\n")

    # Standardize newlines
    s = _normalize_newlines(s)

    # De-hyphenate line-break words: e.g., "organ-\nisms" -> "organisms"
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)

    # Remove extra spaces around newlines
    s = re.sub(r"[ \t]+\n", "\n", s)

    # Compress multiple blank lines to a single blank line
    s = re.sub(r"\n{3,}", "\n\n", s)

    return s.strip()

def _split_page_into_paragraph_docs(page_doc: Document, pdf_name: str) -> List[Document]:
    text = _clean_text(page_doc.page_content or "")
    raw_lines = text.split("\n")
    lines = [ln.rstrip() for ln in raw_lines]

    page_zero_based = page_doc.metadata.get("page", 0) or 0
    page_num = int(page_zero_based) + 1

    paras: List[Document] = []

    def flush(buf_lines: List[tuple[int, str]]):
        if not buf_lines:
            return
        start_line = buf_lines[0][0]
        end_line = buf_lines[-1][0]
        para_text = "\n".join([t for _, t in buf_lines]).strip()
        if not para_text:
            return
        meta = {
            "pdf_name": pdf_name,
            "page": page_num,          
            "para_no": len(paras) + 1,
            "line_start": start_line,
            "line_end": end_line,
        }
        paras.append(Document(page_content=para_text, metadata=meta))

    has_blank_seps = any(ln.strip() == "" for ln in lines)

    if has_blank_seps:
        buf: List[tuple[int, str]] = []
        logical_line_no = 0
        for raw in lines:
            logical_line_no += 1
            if raw.strip() == "":
                flush(buf)
                buf = []
            else:
                buf.append((logical_line_no, raw))
        flush(buf)
    else:
        SENT_END = re.compile(r"[\.!?…][\"')\]]?$")
        MAX_LINES = 8
        MAX_CHARS = 800

        buf: List[tuple[int, str]] = []
        char_count = 0
        logical_line_no = 0

        def should_break(next_line: str) -> bool:
            if not buf:
                return False
            last_text = buf[-1][1].strip()
            if len(buf) >= 2 and SENT_END.search(last_text):
                return True
            if len(buf) >= MAX_LINES or char_count >= MAX_CHARS:
                return True
            return False

        for raw in lines:
            logical_line_no += 1
            buf.append((logical_line_no, raw))
            char_count += len(raw)

            _ = lines[logical_line_no] if logical_line_no < len(lines) else ""

            if should_break(_):
                flush(buf)
                buf = []
                char_count = 0
        flush(buf)

    if not paras and text.strip():
        meta = {
            "pdf_name": pdf_name,
            "page": page_num,
            "para_no": 1,
            "line_start": 1,
            "line_end": len(lines),
        }
        paras.append(Document(page_content=text.strip(), metadata=meta))
    return paras

def pdf_to_paragraph_docs(file_path: str) -> List[Document]:
    pdf_name = Path(file_path).name
    pages = load_pdf_pages(file_path)
    para_docs: List[Document] = []
    for page_doc in pages:
        para_docs.extend(_split_page_into_paragraph_docs(page_doc, pdf_name))
    return para_docs

def load_many_pdfs_to_paragraph_docs(file_paths: Iterable[str]) -> List[Document]:
    all_docs: List[Document] = []
    for p in file_paths:
        all_docs.extend(pdf_to_paragraph_docs(p))
    return all_docs

def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model="nomic-embed-text")

def index_files_exist(index_dir: Path, index_name: str) -> bool:
    return (
        (index_dir / f"{index_name}.faiss").exists()
        and (index_dir / f"{index_name}.pkl").exists()
    )

def build_faiss_from_docs(
    docs: List[Document],
    index_dir: Path,
    index_name: str = DEFAULT_INDEX_NAME,
) -> FAISS:
    embeddings = get_embeddings()
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(str(index_dir), index_name=index_name)
    return vs

def load_faiss(index_dir: Path, index_name: str = DEFAULT_INDEX_NAME) -> Optional[FAISS]:
    if not index_files_exist(index_dir, index_name):
        return None
    return FAISS.load_local(
        str(index_dir),
        get_embeddings(),
        index_name=index_name,
        allow_dangerous_deserialization=True,
    )

def search_top_k(
    vs: FAISS,
    query: str,
    k: int = 3,
    pdf_filter: Optional[set[str]] = None,
    oversample: int = 25,
    use_mmr: bool = True,
    fetch_k: int = 50,
    lambda_mult: float = 0.5,
    min_score: Optional[float] = None,
) -> List[Tuple[Document, float]]:
    if use_mmr:
        mmr_docs = vs.max_marginal_relevance_search(
            query, k=max(k, 10), fetch_k=fetch_k, lambda_mult=lambda_mult
        )
        rescored: List[Tuple[Document, float]] = []
        scored_pool = vs.similarity_search_with_score(query, k=oversample)
        mmr_texts = {d.page_content for d in mmr_docs}
        for doc, score in scored_pool:
            if doc.page_content in mmr_texts:
                rescored.append((doc, score))
        results = rescored or scored_pool
    else:
        results = vs.similarity_search_with_score(query, k=oversample)

    if pdf_filter:
        results = [(d, s) for (d, s) in results if d.metadata.get("pdf_name") in pdf_filter] or results

    if min_score is not None:
        results = [(d, s) for (d, s) in results if s <= min_score] or results

    results = sorted(results, key=lambda x: x[1])[:k]
    return results

def build_context(results: List[Tuple[Document, float]], max_chars: int = 3500) -> str:
    blocks = []
    used = 0
    for (doc, score) in results:
        m = doc.metadata or {}
        header = (
            f"PDF={m.get('pdf_name','?')} | "
            f"page={m.get('page','?')} | "
            f"para={m.get('para_no','?')} | "
            f"lines={m.get('line_start','?')}-{m.get('line_end','?')} | "
            f"distance={score:.4f}"
        )
        text = (doc.page_content or "").strip()
        block = f"{header}\n{text}"
        if used + len(block) + 2 > max_chars:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)

def make_rag_prompt(question: str, context: str) -> str:
    return f"""
You are a precise assistant. Answer ONLY from the provided PDF context.

GOAL:
- Provide a single, concise answer (1–2 sentences max).
- Bold the exact key phrase or number that answers the question (use Markdown **bold**).
- Do NOT include sources, citations, PDF names, pages, or paragraph numbers in your text.
- Do NOT use code blocks, code fences, or backticks. Output plain Markdown prose only.

CONTEXT (blocks start with "PDF=..., page=..., para=..., lines=..., distance=..."):
{context}

QUESTION:
{question}

RULES:
- If the answer is not present in the context, say you can't find it.
- Do not add extra commentary beyond the concise answer.
- No bullet lists. No headings. No code. Just 1–2 short sentences in plain Markdown.
""".strip()

def stream_llm_answer(
    question: str,
    results: List[Tuple[Document, float]],
    model: str = "llama3.1:8b-instruct-q4_K_M",
    temperature: float = 0.3,
) -> Generator[str, None, None]:
    context = build_context(results)
    prompt = make_rag_prompt(question, context)
    stream = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": temperature,
            "num_predict": 512,
        },
        stream=True,
    )
    for part in stream:
        token = part.get("message", {}).get("content", "")
        if token:
            yield token

def _extract_quoted_phrases(q: str) -> List[str]:
    phrases = re.findall(r'"([^"]+)"|\'([^\']+)\'', q or "")
    return [a or b for (a, b) in phrases if (a or b)]

def _keywords_from_query(q: str, max_terms: int = 6, min_len: int = 3) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9_-]+", (q or "").lower())
    tokens = [t for t in tokens if len(t) >= min_len and t not in {
        "a","an","and","are","as","at","be","by","for","from","has","have","he","her","his","i",
        "in","is","it","its","of","on","or","our","she","that","the","their","them","they","this",
        "to","was","we","were","will","with","you","your","yours","about","what","which","who",
        "whom","when","where","why","how","does","do","did"
    }]
    return sorted(set(tokens), key=lambda x: (-len(x), x))[:max_terms]

def highlight_for_streamlit(query: str, text: str) -> str:
    if not text:
        return ""
    safe = html.escape(text)
    phrases = _extract_quoted_phrases(query) or _keywords_from_query(query)

    highlighted = safe
    for p in phrases:
        if not p.strip():
            continue
        p_escaped = re.escape(html.escape(p))
        pat = re.compile(p_escaped, flags=re.IGNORECASE)
        highlighted = pat.sub(lambda m: f'<span class="hl">{m.group(0)}</span>', highlighted)

    return highlighted.replace("\n", "<br/>")

def highlight_lines_for_streamlit(query: str, text: str) -> str:
    if not text:
        return ""

    phrases = _extract_quoted_phrases(query) or _keywords_from_query(query)
    matchers = [re.compile(re.escape(p), flags=re.IGNORECASE) for p in phrases if p.strip()]

    html_lines: List[str] = []
    for raw_line in text.split("\n"):
        has_match = any(m.search(raw_line) for m in matchers) if matchers else False
        safe_line = html.escape(raw_line)
        if has_match:
            html_lines.append(f'<div class="hl-line">{safe_line}</div>')
        else:
            html_lines.append(f'<div class="line">{safe_line}</div>')
    return "\n".join(html_lines)

def compute_index_key(uploaded_meta: List[tuple[str, int]]) -> str:
    h = hashlib.sha256()
    for name, size in sorted(uploaded_meta):
        h.update(name.encode("utf-8"))
        h.update(str(size).encode("utf-8"))
    return h.hexdigest()[:16]