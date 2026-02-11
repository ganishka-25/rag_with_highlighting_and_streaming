from pathlib import Path
import streamlit as st
import fitz
import re
from typing import List

from rag import (
    DATA_DIR, INDEX_ROOT, DEFAULT_INDEX_NAME,
    load_faiss, build_faiss_from_docs,
    load_many_pdfs_to_paragraph_docs,
    search_top_k, compute_index_key,
    highlight_for_streamlit,
    highlight_lines_for_streamlit,
    stream_llm_answer,
)

def _normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _tokenize_lower(s: str) -> List[str]:
    return re.findall(r"[^\s]+", (s or "").lower())

def _find_phrase_rects_by_words(page: fitz.Page, phrase: str) -> List[fitz.Rect]:
    """
    Find rectangles for a phrase by scanning the page's word list.
    - resilient to ligatures, hyphenation, multi-line phrases
    Returns list of Rects (one per contiguous line segment).
    """
    phrase = _normalize_spaces(phrase)
    if not phrase:
        return []

    words = page.get_text("words")
    if not words:
        return []

    # sort reading order
    words.sort(key=lambda w: (w[5], w[6], w[7]))
    tokens = [w[4].lower() for w in words]
    target = _tokenize_lower(phrase)
    if not target:
        return []

    rects: List[fitz.Rect] = []
    tlen = len(target)
    i = 0
    while i <= len(tokens) - tlen:
        window = tokens[i:i+tlen]
        if window == target:
            # split across lines into per-line segments
            start = i
            end = i + tlen - 1
            seg_start = start
            seg_line = words[start][6]
            for j in range(start + 1, end + 2):
                next_line = words[j][6] if j <= end else None
                if j > end or next_line != seg_line:
                    r0 = words[seg_start]
                    r1 = words[j-1]
                    rects.append(fitz.Rect(r0[0], r0[1], r1[2], r1[3]))
                    if j <= end:
                        seg_start = j
                        seg_line = words[j][6]
            i += tlen
        else:
            i += 1
    return rects

def render_pdf_page_with_highlights(
    pdf_path: str,
    page_num: int,
    phrases: List[str],
    dpi: int = 180,
    highlight_color=(1, 1, 0), 
    fill_opacity=0.35
) -> bytes:
    """
    Render a PDF page as PNG with visible highlights for each phrase occurrence.
    Uses:
      - Word-based matching (robust),
      - Translucent overlay rectangles (guaranteed to show),
      - (Optional) highlight annotations (visible in external viewers).
    Returns PNG bytes.
    """
    doc = fitz.open(pdf_path)
    try:
        assert 1 <= page_num <= len(doc), f"Invalid page number {page_num} for '{pdf_path}'"
        page = doc[page_num - 1]

        all_rects: List[fitz.Rect] = []
        for p in (phrases or []):
            p = _normalize_spaces(p)
            if not p:
                continue
            rects = _find_phrase_rects_by_words(page, p)

            if not rects:
                try:
                    flags = 0
                    try: flags |= fitz.TEXT_DEHYPHENATE
                    except Exception: pass
                    try: flags |= fitz.TEXT_IGNORECASE
                    except Exception: pass
                    try: flags |= fitz.TEXT_PRESERVE_LIGATURES
                    except Exception: pass
                    rects = page.search_for(p, flags=flags)
                except TypeError:
                    rects = page.search_for(p)

            all_rects.extend(rects)

        if all_rects:
            shape = page.new_shape()
            for r in all_rects:
                shape.draw_rect(r)
            shape.finish(
                color=None,                
                fill=highlight_color,       
                fill_opacity=fill_opacity,  
            )
            shape.commit(overlay=True)

            for r in all_rects:
                try:
                    annot = page.add_highlight_annot(r)
                    annot.set_opacity(fill_opacity)
                    annot.update()
                except Exception:
                    pass

        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, annots=True, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()

_STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","have","he","her","his","i",
    "in","is","it","its","of","on","or","our","she","that","the","their","them","they","this",
    "to","was","we","were","will","with","you","your","yours","about","what","which","who",
    "whom","when","where","why","how","does","do","did"
}

def _extract_quoted(q: str) -> List[str]:
    pairs = re.findall(r'"([^"]+)"|\'([^\']+)\'', q or "")
    return [a or b for (a, b) in pairs if (a or b)]

def _keywords(q: str, min_len: int = 3, max_terms: int = 6) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9_-]+", (q or "").lower())
    toks = [t for t in tokens if len(t) >= min_len and t not in _STOPWORDS]
    toks = sorted(set(toks), key=lambda x: (-len(x), x))
    return toks[:max_terms]

def pick_phrases_to_highlight(user_q: str, para_text: str, max_phrases: int = 4) -> List[str]:
    quoted = _extract_quoted(user_q)
    if quoted:
        return quoted[:max_phrases]

    kws = set(_keywords(user_q))
    if not kws:
        cleaned = (user_q or "").strip()
        return [cleaned] if cleaned else []

    lines = [ln.strip() for ln in (para_text or "").split("\n") if ln.strip()]
    def score_line(ln: str) -> int:
        low = ln.lower()
        return sum(1 for k in kws if k in low)
    ranked = sorted(lines, key=score_line, reverse=True)
    top = [ln for ln in ranked if ln] or []
    return top[:max_phrases]

st.set_page_config(page_title="PDF Chatbot (RAG)", layout="wide")
st.title("PDF Chatbot")

st.markdown("""
<style>
.hl {
  background-color: #e5e7eb; 
  padding: 0 .15em;
  border-radius: .15em;
}
.hl-line {
  background-color: #f3f4f6; 
  display: block;
  padding: 2px 4px;
  margin: 0 0 2px 0;
  border-radius: 3px;
  border: 1px solid #e5e7eb; 
}
.line {
  display: block;
  padding: 2px 4px;
  margin: 0 0 2px 0;
}
.meta {
  color: #6b7280;
  font-size: 0.95rem;
  margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)

# Session defaults
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0
if "current_index_dir" not in st.session_state:
    st.session_state.current_index_dir = ""
if "current_pdf_names" not in st.session_state:
    st.session_state.current_pdf_names = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_filter" not in st.session_state:
    st.session_state.pdf_filter = set()

with st.sidebar:
    st.header("Upload & Process")
    uploaded_files = st.file_uploader("Choose one or more PDFs", type=["pdf"], accept_multiple_files=True)
    process_clicked = st.button("Process PDFs")
    if st.button("Celebrate"):
        st.balloons()

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            saved_paths = []
            uploaded_meta = []

            DATA_DIR.mkdir(parents=True, exist_ok=True)

            for up in uploaded_files:
                pdf_path = DATA_DIR / up.name
                bytes_data = up.read()
                with open(pdf_path, "wb") as f:
                    f.write(bytes_data)
                saved_paths.append(str(pdf_path))
                uploaded_meta.append((up.name, len(bytes_data)))

            st.session_state.saved_paths = saved_paths
            st.session_state.pdf_name_to_path = {Path(p).name: p for p in saved_paths}

            idx_key = compute_index_key(uploaded_meta)
            file_index_dir = INDEX_ROOT / idx_key

            with st.status("Processing…", expanded=True) as status:
                st.write("Loading PDFs → pages → paragraphs…")
                para_docs = load_many_pdfs_to_paragraph_docs(saved_paths)
                st.write(f"✅ Extracted {len(para_docs)} paragraph docs")

                file_index_dir.mkdir(parents=True, exist_ok=True)
                st.write("Embedding paragraphs + building FAISS index…")
                _ = build_faiss_from_docs(para_docs, file_index_dir, index_name=DEFAULT_INDEX_NAME)
                st.write("✅ Embeddings computed & FAISS index built")
                st.write("Saving index to disk…")
                st.write("✅ Persisted FAISS to disk")

                st.session_state.index_ready = True
                st.session_state.num_chunks = len(para_docs)
                st.session_state.current_index_dir = str(file_index_dir)
                st.session_state.current_pdf_names = sorted({Path(p).name for p in saved_paths})
                st.session_state.messages = []

                status.update(label="✅ Done", state="complete", expanded=False)

    if st.session_state.get("index_ready") and st.session_state.get("current_pdf_names"):
        selected = st.multiselect(
            "Filter search to these PDFs (optional)",
            options=st.session_state.current_pdf_names,
            default=st.session_state.current_pdf_names,
        )
        st.session_state.pdf_filter = set(selected)

st.subheader("Chat with your PDFs")
if not st.session_state.index_ready:
    st.info("Upload and process one or more PDFs from the left sidebar.")
else:
    index_dir = Path(st.session_state.current_index_dir)
    vs = load_faiss(index_dir, index_name=DEFAULT_INDEX_NAME)
    if vs is None:
        st.error("Index files not found (index.faiss / index.pkl). Please click 'Process PDFs' to build the index.")
    else:
        st.caption(
            f"Index ready for {len(st.session_state.current_pdf_names)} PDFs "
            f"({', '.join(st.session_state.current_pdf_names)}) with {st.session_state.num_chunks} paragraphs."
        )

        for msg in st.session_state.messages:
            box = st.chat_message(msg["role"])
            if msg.get("is_html"):
                box.markdown(msg["content"], unsafe_allow_html=True)
            else:
                box.write(msg["content"])

        user_q = st.chat_input("Ask your question about the PDFs")
        if user_q:
            st.session_state.messages.append({"role": "user", "content": user_q})
            st.chat_message("user").write(user_q)

            try:
                results = search_top_k(
                    vs, user_q, k=3,
                    pdf_filter=(st.session_state.pdf_filter or None),
                    oversample=50,
                    use_mmr=True,
                    fetch_k=80,
                    lambda_mult=0.5,
                    min_score=None
                )
            except Exception as e:
                st.error(f"Retrieval error: {e}")
                results = []

            with st.expander("Top 3 Relevant Paragraphs", expanded=False):
                for i, (doc, score) in enumerate(results, start=1):
                    m = doc.metadata or {}
                    st.markdown(
                        f"**Hit {i}** — "
                        f"**PDF:** `{m.get('pdf_name','?')}` | "
                        f"**page:** `{m.get('page','?')}` | "
                        f"**paragraph:** `{m.get('para_no','?')}` | "
                        f"**lines:** `{m.get('line_start','?')}-{m.get('line_end','?')}` | "
                        f"**distance:** `{score:.4f}`"
                    )
                    highlighted = highlight_for_streamlit(user_q, doc.page_content or "")
                    st.markdown(highlighted, unsafe_allow_html=True)
                    st.divider()

            assistant_box = st.chat_message("assistant")
            if results:
                # Only the closest chunk for the LLM
                best_doc, best_score = results[0]

                try:
                    stream = stream_llm_answer(
                        question=user_q,
                        results=[(best_doc, best_score)],
                        model="llama3.1:8b-instruct-q4_K_M",
                        temperature=0.2
                    )
                    ph = assistant_box.empty()
                    buf = ""

                    for token in stream:
                        buf += token
                        # Live preview as plain markdown (optional). You can throttle updates if needed.
                        safe_live = buf
                        # Don't render code style even if model tries backticks
                        safe_live = safe_live.replace("```", "").replace("`", "")
                        ph.markdown(safe_live)

                    # Final cleanup (strip stray backticks/fences, extra whitespace)
                    final_text = buf.strip().replace("```", "").replace("`", "")
                    final_text = re.sub(r"\n{3,}", "\n\n", final_text)

                    # Replace the live preview with the cleaned final
                    ph.markdown(final_text)

                    # --- Render the source UNDER the answer, in a neat box ---
                    m = best_doc.metadata or {}
                    source_html = (
                        f"<div class='source-box'>"
                        f"<strong>Source</strong>: "
                        f"<code>{m.get('pdf_name','?')}</code>, "
                        f"page <strong>{m.get('page','?')}</strong>, "
                        f"paragraph <strong>{m.get('para_no','?')}</strong>"
                        f"</div>"
                    )
                    assistant_box.markdown(source_html, unsafe_allow_html=True)

                    # Save to history (answer only; we skip duplicating source lines in history)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": final_text,
                        "is_html": False
                    })

                    # --- Render the actual PDF page with highlights (LLM mode) ---
                    pdf_name = m.get("pdf_name")
                    page_num = int(m.get("page", 1) or 1)
                    pdf_map = st.session_state.get("pdf_name_to_path", {})
                    pdf_path = pdf_map.get(pdf_name)

                    if pdf_path:
                        phrases = pick_phrases_to_highlight(user_q, best_doc.page_content or "", max_phrases=4)
                        try:
                            img_bytes = render_pdf_page_with_highlights(
                                pdf_path, page_num, phrases, dpi=180
                            )
                            if not img_bytes:
                                assistant_box.write("(No image bytes returned.)")
                            else:
                                assistant_box.image(
                                    img_bytes,
                                    caption=f"{pdf_name} — page {page_num} (highlighted)",
                                    width="stretch"
                                )
                        except Exception as e:
                            assistant_box.write(f"(Could not render PDF page highlight: {e})")
                    else:
                        assistant_box.write("(PDF file path not found to render the page.)")

                except Exception as e:
                    err_msg = f"LLM error: {e}"
                    assistant_box.write(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
            else:
                not_found = "I couldn’t find an exact paragraph matching your query in the indexed PDFs."
                assistant_box.write(not_found)
                st.session_state.messages.append({"role": "assistant", "content": not_found})

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

