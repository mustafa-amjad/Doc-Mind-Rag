"""DocMind: Streamlit UI with login, saved chats, pinned chats and chat memory.
Layout ("Evidence Log"): an emerald sidebar with the chats and this chat's documents, and a numbered list of
questions where each answer sits next to the passages it came from.
Run with:  streamlit run app.py"""
import html  # escapes user text placed inside st.html
import re  # used to clean whitespace in snippets
import shutil  # deletes a chat's saved index folder
from pathlib import Path  # builds file paths that work on Windows and Mac

import streamlit as st

from docmind import auth, config, cookies, db, evidence, ocr, voice
from docmind.embedder import Embedder
from docmind.llm import LLM, NOT_FOUND, friendly_error
from docmind.loader import SUPPORTED_TYPES, fetch_url
from docmind.files import how_read
from docmind.jarvis import JARVIS, clip_from_event, is_stop_command
from docmind.pipeline import RAGPipeline
from docmind.reranker import Reranker

DEFAULT_TITLE = "New chat"
PLAN = "Free plan"  # every DocMind account is free; there are no paid plans

st.set_page_config(  # must be the FIRST Streamlit call
    page_title="DocMind",
    page_icon=str(Path(__file__).parent / "assets" / "favicon.png"),  # the DocMind mark
    layout="wide",
    initial_sidebar_state="expanded",
)

SUGGESTIONS = [  # one-click starter questions shown after indexing
    "Summarize the main points",
    "What are the key findings?",
    "List important dates, figures and names",
]
WORDMARK = '<span class="ev-word">Doc<span>Mind</span></span>'  # "Mind" is peach in the sidebar, orange elsewhere

# Copies an answer to the clipboard. A tiny component because Streamlit has no copy button for plain text.
COPY = st.components.v2.component(
    "docmind_copy",
    html='<button type="button" class="copy">Copy</button>',
    css="""
.copy { height: 32px; padding: 0 12px; border: 1px solid #E3DFD3; border-radius: 10px; background: #fff;
  color: #1C1B18; font: 500 13px 'Public Sans', system-ui, sans-serif; cursor: pointer; }
.copy:hover { border-color: #C2410C; color: #C2410C; }
.copy:focus-visible { outline: 2px solid #0B5D45; outline-offset: 2px; }
""",
    js="""
export default function (component) {
  const { data, parentElement } = component
  const button = parentElement.querySelector("button")
  if (!button || !data) return
  button.onclick = async () => {
    try { await navigator.clipboard.writeText(data.text || ""); button.textContent = "Copied" }
    catch (error) { button.textContent = "Copy failed" }
    setTimeout(() => { button.textContent = "Copy" }, 1500)
  }
}
""",
)

# Reads answers aloud with the browser's own speech voice (no API call). Each request has an id, so an
# answer is spoken once, not again on every rerun; "Listen" sends a new id to hear it again.
SPEAKER = st.components.v2.component(
    "docmind_speaker",
    html="<span hidden></span>",
    js="""
export default function (component) {
  const { data } = component
  const synth = window.speechSynthesis
  if (!synth || !data || !data.id || !data.text) return
  let last = ""
  try { last = sessionStorage.getItem("docmind_spoken") || "" } catch (error) {}
  if (last === data.id) return
  try { sessionStorage.setItem("docmind_spoken", data.id) } catch (error) {}
  synth.cancel()
  const say = () => {
    const line = new SpeechSynthesisUtterance(data.text)
    const voices = synth.getVoices()
    const english = voices.filter(v => /^en/i.test(v.lang))
    line.voice = english.find(v => /natural|online|google|samantha|aria|jenny/i.test(v.name)) || english[0] || null
    line.lang = line.voice ? line.voice.lang : "en-US"
    synth.speak(line)
  }
  if (synth.getVoices().length) say(); else synth.addEventListener("voiceschanged", say, { once: true })
}
""",
)

# Small page behaviours CSS can't do alone (styles in assets/docmind.css, "Component polish"):
# the message box floats with a shadow only while there is content under it, and "/" jumps to it.
POLISH = st.components.v2.component(
    "docmind_polish",
    html="<span hidden></span>",
    js="""
export default function () {
  if (window.__docmindPolish) return
  window.__docmindPolish = true
  const scroller = () => {
    const main = document.querySelector('[data-testid="stMain"]')
    return main && main.scrollHeight > main.clientHeight + 2 ? main : document.scrollingElement
  }
  let queued = false
  const check = () => {
    if (queued) return
    queued = true
    requestAnimationFrame(() => {
      queued = false
      const box = scroller()
      document.body.dataset.evBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 24 ? "1" : "0"
      const focused = document.querySelector('[class*="st-key-row_s"][class*="_focus"]')  // a reference was clicked
      if (focused && !focused.dataset.evSeen) {
        focused.dataset.evSeen = "1"
        const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches
        focused.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" })
      }
    })
  }
  document.addEventListener("scroll", check, true)
  window.addEventListener("resize", check)
  new MutationObserver(check).observe(document.body, { childList: true, subtree: true })
  setInterval(check, 1500)  // answers arrive without a scroll event
  check()
  document.addEventListener("keydown", event => {
    const active = document.activeElement
    const typing = active && (/^(INPUT|TEXTAREA|SELECT)$/.test(active.tagName) || active.isContentEditable)
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey || typing) return
    const ask = document.querySelector('[data-testid="stChatInputTextArea"]')
    if (ask) { event.preventDefault(); ask.focus() }
  })
  // First visit: a small note above Talk says what the robot does, once (remembered in this browser)
  const seen = () => { try { return localStorage.getItem("docmind_talk_hint") === "1" } catch (e) { return true } }
  const remember = () => { try { localStorage.setItem("docmind_talk_hint", "1") } catch (e) {} }
  const hint = () => {
    const talk = document.querySelector(".st-key-open_jarvis")
    if (!talk || seen() || talk.querySelector(".talk-hint")) return
    const note = document.createElement("div")
    note.className = "talk-hint"
    note.setAttribute("role", "note")
    note.innerHTML = "<b>Talk to your documents</b>Press the robot and ask out loud. DocMind answers from your files, " +
      "reads the answer to you, then listens for the next question.<br><button type='button'>Got it</button>"
    note.querySelector("button").onclick = () => { remember(); note.remove() }
    talk.querySelector("button").addEventListener("click", remember, { once: true })
    talk.appendChild(note)
  }
  new MutationObserver(hint).observe(document.body, { childList: true, subtree: true })
  hint()
}
""",
)


def queue_speech(index: int, text: str, again: bool = False) -> None:
    """Read this answer aloud on the next draw of the speaker."""
    count = st.session_state.get("speech_count", 0) + (1 if again else 0)
    st.session_state.speech_count = count
    st.session_state.speak = {"id": f"{st.session_state.chat_id}-{index}-{count}", "text": voice.speech_text(text)}
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")  # characters Streamlit markdown would interpret


# ====================== small helpers ======================
def md_escape(value) -> str:
    """Make any text (file names, PDF passages) safe to show inside Streamlit markdown."""
    return _MD_SPECIAL.sub(r"\\\1", str(value))


def shorten(text: str, limit: int = 220) -> str:
    """Collapse whitespace and cut long text at a word boundary, so evidence stays short."""
    text = re.sub(r"\s+", " ", text).strip()  # many spaces/newlines -> one space
    if len(text) <= limit:  # already short, keep as is
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"  # cut, drop the half-word, add dots


@st.cache_resource(show_spinner="Loading models (first run only)...")
def load_models():
    """Heavy models load ONCE and are shared by every browser session."""
    return Embedder(config.EMBED_MODEL), Reranker(config.RERANK_MODEL)


def index_folder(user_id: int, chat_id: int) -> Path:
    """Where this chat's chunks + vectors are saved."""
    return config.INDEX_DIR / str(user_id) / str(chat_id)


# ====================== answers ======================
def cited_numbers(text: str, sources: list[dict]) -> list[int]:
    """[n] markers the answer actually uses, in order, that point at a real source."""
    found = []
    for match in re.finditer(r"\[(\d+)\]", text):
        number = int(match.group(1))
        if 1 <= number <= len(sources) and number not in found:
            found.append(number)
    return found


def answer_markdown(text: str) -> str:
    """Show [1] citation markers as small emerald badges, like the web app."""
    text = re.sub("[   ]", " ", text).replace("‑", "-")  # older saved answers: odd spaces/hyphens
    return re.sub(r"\s*\[(\d+)\]", r" :green-badge[\1]", text)


def quote_excerpt(text: str, sentences: list[str], limit: int = 320) -> str:
    """A short quote from the passage that starts at the first cited sentence, so the highlight is visible."""
    flat = re.sub(r"\s+", " ", text).strip()
    start = 0
    for sentence in sentences:
        found = flat.find(re.sub(r"\s+", " ", sentence).strip())
        if found >= 0:
            start = found
            break
    excerpt = flat[start:]
    return shorten(excerpt, limit)


def render_evidence(message: dict, index: int) -> None:
    """Right half of a row: what the documents say, one quote per cited source, each with an Open link."""
    sources, content = message.get("sources", []), message["content"]
    numbers = cited_numbers(content, sources)
    shown = numbers or ([1] if sources else [])  # not found: show the closest passage, labelled as such
    if not shown:
        st.caption("No passage matched this question.")
        return
    for n in shown:
        src = sources[n - 1]
        where = f"{src['source']}, page {src['page']}" + (" (scan, OCR)" if src.get("ocr") else "")
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"srcrow_{index}_{n}"):
            label = where if numbers else f"Closest passage · {where}"
            st.markdown(f":small[:gray[{md_escape(label)}]]")
            st.space("stretch")
            if st.button("Open", key=f"cite_{index}_{n}", type="tertiary",
                         help="Open the page with the cited sentence highlighted"):
                source_dialog(index, n)
        sentences = evidence.pick_sentences(src["text"], content) if numbers else []
        with st.container(key=f"quote_{index}_{n}"):
            st.markdown(readable_passage(quote_excerpt(src["text"], sentences), sentences))
    with st.expander("How this was found", icon=":material/manage_search:"):
        render_answer_extras(sources, message.get("meta", ""), message.get("searched", ""))


def render_answer_text(message: dict, index: int) -> None:
    """Middle of a row: the answer (or "Not in the documents."), then Listen and Copy."""
    content = message["content"]
    if content.strip() == NOT_FOUND:
        st.markdown(":orange[**Not in the documents.**] I couldn't find that in the files ticked for this chat.")
    else:
        st.markdown(answer_markdown(content))
    with st.container(horizontal=True, gap="small", vertical_alignment="center", key=f"acts_{index}"):
        if st.button("Listen", key=f"listen_{index}", help="Read this answer aloud"):
            queue_speech(index, content, again=True)
        COPY(data={"text": re.sub(r"\s*\[\d+\]", "", content)}, key=f"copy_{index}")


def render_question(question: str, spoken: bool) -> None:
    """The question, set as the row's heading."""
    st.html(f'<p class="qq">{html.escape(question)}</p>'
            + ('<p class="asked">Asked by voice</p>' if spoken else ""))


def row_columns(key: str, with_evidence: bool = True):
    """One numbered row of the log: #, question and answer, and (Sources tab) what the documents say."""
    with st.container(key=key):
        return st.columns([0.45, 5.6, 5] if with_evidence else [0.45, 10.6], gap="medium")


CHAT_TAB, SOURCES_TAB = ":material/forum: Chat", ":material/menu_book: Sources"


def show_in_sources(index: int) -> None:
    """A reference chip was clicked: open the Sources tab at that answer (runs before the rerun)."""
    st.session_state.view_tab = SOURCES_TAB
    st.session_state.source_focus = index


def render_references(message: dict, index: int) -> None:
    """Chat tab: only short references (file and page); the passages themselves live in the Sources tab."""
    sources, content = message.get("sources", []), message["content"]
    numbers = cited_numbers(content, sources)
    shown = numbers or ([1] if sources else [])
    if not shown:
        return
    with st.container(horizontal=True, gap="xsmall", vertical_alignment="center", key=f"refs_{index}"):
        st.html('<span class="refs-label">Sources</span>', width="content")
        for n in shown:
            src = sources[n - 1]
            label = f"{n} · {shorten(Path(src['source']).stem, 28)}, p. {src['page']}" if numbers \
                else f"Closest · {shorten(Path(src['source']).stem, 28)}, p. {src['page']}"
            st.button(label, key=f"ref_{index}_{n}", type="tertiary", on_click=show_in_sources, args=(index,),
                      help="See the quoted passage in the Sources tab")


@st.cache_data(show_spinner=False, max_entries=64)
def highlighted_page(path: str, modified: float, page: int, sentences: tuple) -> tuple:
    """A PDF page as an image with the cited sentences highlighted. Returns (image, found_any)."""
    import pypdfium2
    from PIL import Image, ImageDraw

    data = Path(path).read_bytes()
    pdf = pypdfium2.PdfDocument(data)
    try:
        image = pdf[page - 1].render(scale=2).to_pil().convert("RGBA")
    finally:
        pdf.close()
    boxes = evidence.pdf_highlights(data, page, list(sentences))["boxes"] if sentences else []
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for box in boxes:  # PDF points -> pixels (rendered at 2x)
        draw.rounded_rectangle([(box["x0"] - 2) * 2, (box["top"] - 2) * 2, (box["x1"] + 2) * 2, (box["bottom"] + 2) * 2],
                               radius=4, fill=(247, 213, 74, 110))
    return Image.alpha_composite(image, overlay).convert("RGB"), bool(boxes)


def readable_passage(text: str, sentences: list[str]) -> str:
    """Passage as markdown with the cited sentences highlighted; index tags shown as plain labels."""
    def tidy(value: str) -> str:
        value = value.replace("[Image description]", "AI description of the picture:")
        return value.replace("[Image]", "Picture (text read from it):").replace("[Table]", "Table columns:")
    marked = md_escape(tidy(text)).replace("\n", "  \n")
    for sentence in sentences:
        escaped = md_escape(tidy(sentence))
        if escaped and escaped in marked:
            marked = marked.replace(escaped, f":orange-background[{escaped}]", 1)
    return marked


def source_page(message: dict, number: int, user_id: int, chat_id: int | None) -> None:
    """The page behind one citation, with the cited sentences highlighted."""
    source = message["sources"][number - 1]
    notes = [f"Page {source['page']}"] + (["read with OCR"] if source.get("ocr") else []) \
        + (["includes a picture"] if source.get("image") else [])
    st.markdown(f":green-badge[{number}] **{md_escape(source['source'])}**")
    st.caption(" · ".join(notes))
    sentences = evidence.pick_sentences(source["text"], message["content"])
    stored = index_folder(user_id, chat_id) / "files" / Path(source["source"]).name if chat_id else None
    shown_page = False
    if stored and stored.exists() and stored.suffix.lower() == ".pdf":
        try:
            image, found = highlighted_page(str(stored), stored.stat().st_mtime, int(source["page"]), tuple(sentences))
            st.image(image, width="stretch")
            shown_page = True
            if not found and sentences:  # scanned page: show the OCR text with the sentence marked
                st.caption("Text read from this page" + (" with OCR" if source.get("ocr") else ""))
                st.markdown(readable_passage(source["text"], sentences))
        except Exception:
            shown_page = False
    if not shown_page:
        st.markdown(readable_passage(source["text"], sentences))


@st.dialog("Source", width="large")
def source_dialog(message_index: int, number: int) -> None:
    """Opens from a source button under an answer: the real page, the cited sentence highlighted."""
    messages = st.session_state.messages
    if message_index < len(messages) and messages[message_index]["role"] == "assistant":
        source_page(messages[message_index], number, st.session_state.user["id"], st.session_state.chat_id)


def render_answer_extras(sources: list[dict], meta: str, searched: str = "", question: str = "") -> None:
    """Timing, the rewritten search and every passage used, with its re-rank score."""
    details = md_escape(meta)
    if searched and searched.strip().lower() != question.strip().lower():  # memory rewrote the question
        details += f"  \nSearched for: “{md_escape(shorten(searched, 120))}”"
    st.caption(details)
    if sources:
        st.caption(f"Passages used ({len(sources)})")
        for number, src in enumerate(sources, start=1):
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.markdown(f"**{number}.** {md_escape(src['source'])}, page {md_escape(src['page'])}")
                    if "rerank_score" in src:
                        st.badge(f"score {src['rerank_score']:.2f}", color="gray",
                                 help="Cross-encoder re-rank score. Higher means more relevant.")
                    if src.get("ocr"):
                        st.badge("OCR", icon=":material/document_scanner:", color="orange",
                                 help="Read from a scanned page; may contain recognition errors.")
                    if src.get("image"):
                        st.badge("Picture", icon=":material/image:", color="violet",
                                 help="This page includes text read from a picture (OCR) or an AI description "
                                      "of a chart or diagram. Check the original for exact values.")
                st.caption(md_escape(shorten(src["text"], 1200)))


def chat_to_markdown(title: str, messages: list[dict]) -> str:
    """Turn the chat into a .md file the user can download."""
    lines = [f"# {title}", ""]
    for message in messages:
        if message["role"] == "user":
            lines += [f"## Q: {message['content']}", ""]
        else:
            lines += [message["content"], ""]
            pages = sorted({f"{s['source']} p.{s['page']}" for s in message.get("sources", [])})
            if pages:
                lines += [f"_Sources: {', '.join(pages)}_", ""]
    return "\n".join(lines)


# ====================== models (picker under the message box) ======================
@st.cache_data(ttl=3600, show_spinner=False)
def answer_models(_client) -> list[dict]:
    """Groq models that can write DocMind's answers, with their context windows (live from Groq).
    Speech, transcription, safety-filter and tiny-window models are left out."""
    try:
        listed = _client.models.list().data
    except Exception:
        return []
    models = []
    for model in listed:
        info = model.model_dump()
        window = int(info.get("context_window") or 0)
        if (info.get("active", True) and info.get("output_modalities", ["text"]) == ["text"]
                and "text" in (info.get("input_modalities") or ["text"]) and window >= 32_000
                and "guard" not in model.id and "whisper" not in model.id):
            models.append({"id": model.id, "context_window": window})
    return sorted(models, key=lambda m: (m["id"] != config.LLM_MODEL, m["id"]))  # default first, then A-Z


def short_model(model_id: str) -> str:
    """'gpt-oss-120b' for 'openai/gpt-oss-120b'."""
    return model_id.split("/")[-1]


# ====================== documents (sidebar) ======================
def file_rows(chunks: list[dict]) -> list[dict]:
    """One row per indexed file: pages, passages and how it was read."""
    rows = {}
    for chunk in chunks:
        row = rows.setdefault(chunk["source"], {"name": chunk["source"], "pages": set(), "passages": 0})
        row["pages"].add(chunk["page"])
        row["passages"] += 1
    return [{"name": r["name"], "pages": len(r["pages"]), "passages": r["passages"],
             "read_as": how_read(chunks, r["name"])} for r in rows.values()]


def render_sidebar_documents(pipeline: RAGPipeline, chat_id: int | None) -> None:
    """This chat's files as ticks: untick one to leave it out of answers. Then the Add button."""
    with st.container(key="side_docs"):
        st.html('<p class="side-label">Documents in this chat</p>')
        if not pipeline.is_ready:
            st.caption("No files yet.")
        for row in file_rows(pipeline.chunks) if pipeline.is_ready else []:
            st.checkbox(shorten(row["name"], 34), value=True, key=f"use_{chat_id}_{row['name']}")  # untick: left out
        if st.button("Add files or a link", key="add_files", width="stretch"):
            add_files_dialog()
        for warning in st.session_state.get("ingest_warnings", []):  # e.g. vision model unavailable
            st.warning(warning, icon=":material/warning:")


@st.dialog("Add files or a link")
def add_files_dialog() -> None:
    """Upload files or paste a link, with the reading options for scans and charts."""
    prefs = st.session_state.prefs
    ocr_ready = ocr.is_available()
    with st.form("add_form", border=False, clear_on_submit=True):
        uploads = st.file_uploader("Files", type=SUPPORTED_TYPES, accept_multiple_files=True,
                                   help="PDF, Word, text, Markdown, HTML or an image (PNG, JPG, WEBP, BMP, GIF, TIFF)")
        link = st.text_input("Or a link", placeholder="A web page or PDF link")
        read_scans = st.toggle("Read scans and images", value=prefs["ocr"] and ocr_ready, disabled=not ocr_ready,
                               help=f"Reads scanned PDF pages, image files, and the words inside charts and "
                                    f"screenshots in PDF and Word files. Slower; up to {config.MAX_OCR_PAGES} scanned "
                                    f"pages and {config.MAX_IMAGES_PER_FILE} pictures per file.")
        describe = st.toggle("Describe charts with AI", value=prefs["describe"],
                             help=f"Sends each picture to the Groq vision model ({config.VISION_MODEL}) and indexes "
                                  f"its description, so questions about charts and diagrams can be answered. Up to "
                                  f"{config.MAX_VISION_IMAGES} pictures per file; uses API quota.")
        if st.form_submit_button("Add to chat", type="primary", width="stretch"):
            prefs["ocr"], prefs["describe"] = read_scans, describe  # also used for files sent with the + button
            if not uploads and not link.strip():
                st.warning("Choose a file or paste a link first.")
                return
            if uploads:
                st.session_state.pending_uploads = [(f.name, f.getvalue()) for f in uploads]
            if link.strip():
                st.session_state.pending_link = link.strip()
            st.rerun()


def search_scope(pipeline: RAGPipeline, chat_id: int | None) -> list[str]:
    """Files ticked in the documents panel; [] means every file (nothing unticked)."""
    if not pipeline.is_ready:
        return []
    ticked = [name for name in pipeline.file_names if st.session_state.get(f"use_{chat_id}_{name}", True)]
    return [] if len(ticked) == len(pipeline.file_names) else ticked


def add_files_to_chat(files: list[tuple[str, bytes]]) -> None:
    """Read files into this chat (with the reading options from the sidebar), save them, report back."""
    pipeline: RAGPipeline = st.session_state.pipeline
    user_id = st.session_state.user["id"]
    prefs = st.session_state.prefs
    use_ocr = prefs["ocr"] and ocr.is_available()
    describe = prefs["describe"]
    st.session_state.stats = pipeline.ingest(files, append=True, ocr=use_ocr, describe_images=describe)
    if st.session_state.chat_id is None:  # first save: create the chat now
        st.session_state.chat_id = db.create_chat(user_id, Path(files[0][0]).stem[:40] or DEFAULT_TITLE)
    saved = index_folder(user_id, st.session_state.chat_id)
    pipeline.save(saved)  # keep the index for later
    (saved / "files").mkdir(parents=True, exist_ok=True)
    for name, data in files:  # originals, so the source pop-up can show the real page
        (saved / "files" / Path(name).name).write_bytes(data)
    stats = st.session_state.stats
    message = f"Added {len(files)} file{'s' if len(files) != 1 else ''}."
    if stats.get("ocr_pages"):
        message += f" {stats['ocr_pages']} scanned page{'s' if stats['ocr_pages'] != 1 else ''} read."
    if stats.get("image_pages"):
        message += f" Text found in pictures on {stats['image_pages']} page{'s' if stats['image_pages'] != 1 else ''}."
    st.session_state.flash = message
    st.session_state.ingest_warnings = stats.get("warnings", [])


# ====================== conversation (center) ======================
def welcome() -> None:
    """Empty chat: what DocMind does, in three steps."""
    st.html('<div class="hello"><h2>Ask your documents</h2>'
            '<p>Answers come only from your files, and every answer shows the page it came from.</p></div>')
    steps = [("1", "Add files", "Use Add files or a link in the sidebar for PDFs, Word files, text, images or a "
                                "web page. The + in the message box works too."),
             ("2", "Ask a question", "Type it in the box below, or press Talk to your docs and ask out loud. "
                                     "Follow-up questions keep their context."),
             ("3", "Check the source", "Click a source under an answer to open its page, sentence highlighted.")]
    with st.container(horizontal=True, gap=None, key="steps"):
        for number, title, text in steps:
            with st.container(key=f"step_{number}"):
                st.html(f'<span class="step-num">{number}</span>')
                st.markdown(f"**{title}**")
                st.caption(text)


def render_composer(chat_id: int | None, has_files: bool, next_number: int):
    """Message box, numbered as the next row of the log (attach files with the +, speak with the mic), and
    under it the model picker, the read-aloud switch and token use."""
    with st.container(key="composer"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key="ask_row"):
            st.html(f'<span class="idx next">{next_number}</span>', width="content")
            value = st.chat_input("Ask the next question, or tap the mic" if has_files else "Attach files with +, then ask",
                                  accept_file="multiple", file_type=SUPPORTED_TYPES, accept_audio=True, key="ask_box")
        SPEAKER(data=st.session_state.get("speak"), key="speaker", height=1)
        POLISH(key="polish", height=1)
        llm = st.session_state.llm
        models = answer_models(llm.client) or [{"id": llm.model, "context_window": None}]
        ids = [m["id"] for m in models]
        if llm.model not in ids:
            ids.insert(0, llm.model)
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key="composer_meta"):
            st.toggle("Read aloud", key="read_aloud", help="Read every answer aloud. Answers to spoken questions "
                                                           "are always read aloud.")
            st.space("stretch")  # everything about the model sits together on the right
            chosen = st.selectbox("Model", ids, index=ids.index(llm.model), format_func=short_model,
                                  key="model_choice", label_visibility="collapsed", width=190,
                                  help="Groq model that writes the answers. The list comes live from Groq.")
            llm.model = chosen
            window = next((m["context_window"] for m in models if m["id"] == chosen), None)
            used = (st.session_state.get("context_usage") or {}).get(chat_id)
            tokens = used["prompt_tokens"] if used else 0
            text = f"{tokens:,} / {window:,} tokens" if window else f"{tokens:,} tokens"
            st.markdown(f":small[:gray[:material/memory: {text}]]", width="content",
                        help="Tokens the last answer sent to the model (rules, passages found and recent chat), "
                             "out of the model's context window.")
            if window:
                with st.container(width=70, key="token_bar"):
                    st.progress(min(tokens / window, 1.0))
            if st.button("Talk to your docs", key="open_jarvis", icon=":material/smart_toy:",
                         help="Ask out loud instead of typing. DocMind listens, answers from the files in this chat, "
                              "reads the answer to you and listens again. Say \"stop\" to interrupt; End closes it."):
                st.session_state.jarvis_open = True
                st.session_state.jarvis_view = {"turn": 0, "status": "idle"}
                st.rerun()
    return value


# ====================== session state: which user, which chat ======================
def fresh_pipeline() -> RAGPipeline:
    return RAGPipeline(st.session_state.embedder, st.session_state.reranker, st.session_state.llm)


def new_chat() -> None:
    """Blank chat. Nothing is saved to the database until the user uploads or asks something."""
    st.session_state.chat_id = None
    st.session_state.messages = []
    st.session_state.go_chat = True  # a new chat opens on the Chat tab
    st.session_state.pop("source_focus", None)
    st.session_state.pipeline = fresh_pipeline()
    st.session_state.stats = None
    st.session_state.confirm_delete = None
    st.session_state.ingest_warnings = []


def open_chat(chat_id: int) -> None:
    """Switch to a saved chat: load its messages from SQLite and its index from disk."""
    user_id = st.session_state.user["id"]
    if db.get_chat(chat_id, user_id) is None:  # not found or not yours
        new_chat()
        return
    st.session_state.chat_id = chat_id
    st.session_state.messages = db.get_messages(chat_id, user_id)
    st.session_state.go_chat = True  # another chat opens on the Chat tab
    st.session_state.pop("source_focus", None)
    pipeline = fresh_pipeline()
    folder = index_folder(user_id, chat_id)
    st.session_state.stats = pipeline.load(folder) if (folder / "chunks.json").exists() else None
    st.session_state.pipeline = pipeline
    st.session_state.confirm_delete = None
    st.session_state.ingest_warnings = []


def start_login(user: dict) -> None:
    """Log in for this tab AND remember the user in the browser (survives refresh)."""
    st.session_state.user = user
    cookies.queue_set(auth.create_session(user["id"]))


def logout() -> None:
    auth.end_session(cookies.read_token())  # kill the saved login so the old token stops working
    cookies.queue_clear()  # and remove it from the browser
    for key in ("user", "chat_id", "messages", "pipeline", "stats", "confirm_delete", "pending_question", "prefs"):
        st.session_state.pop(key, None)


# ====================== login screen ======================
def page_header(title: str = "Sign in to DocMind", note: str = "") -> None:
    """Title block for the sign-in screens: the DocMind logo, then the title."""
    st.space("large")
    st.html(f'<div class="brand brand-lg">{WORDMARK}</div>')
    st.title(title, anchor=False)
    if note:
        st.caption(note)


def render_auth() -> None:
    _, middle, _ = st.columns([1, 1.3, 1])
    with middle:
        page_header()
        login_tab, signup_tab, forgot_tab = st.tabs(["Sign in", "Create account", "Reset password"])
        with login_tab:
            with st.form("login_form", border=False):
                username = st.text_input("Username", key="login_user")
                password = st.text_input("Password", type="password", key="login_pass")
                submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
            if submitted:
                try:
                    user = auth.login(username, password)
                except ValueError as error:  # locked out after too many wrong attempts
                    st.error(str(error))
                    user = None
                else:
                    if user:
                        start_login(user)
                        st.rerun()
                    else:
                        st.error("Incorrect username or password.")
        with signup_tab:
            with st.form("signup_form", border=False):
                new_user = st.text_input("Username", key="signup_user")
                new_pass = st.text_input("Password (at least 8 characters)", type="password", key="signup_pass")
                confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
                created = st.form_submit_button("Create account", type="primary", width="stretch")
            if created:
                if new_pass != confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        created_user = auth.signup(new_user, new_pass)
                        st.session_state.new_recovery_code = created_user.pop("recovery_code")  # shown once, next screen
                        start_login(created_user)
                        st.rerun()
                    except ValueError as error:
                        st.error(str(error))
        with forgot_tab:
            with st.form("forgot_form", border=False):
                st.caption("Use the recovery code you saved when you created your account.")
                forgot_user = st.text_input("Username", key="forgot_user")
                forgot_code = st.text_input("Recovery code", key="forgot_code", placeholder="XXXXX-XXXXX-XXXXX-XXXXX")
                forgot_pass = st.text_input("New password (at least 8 characters)", type="password", key="forgot_pass")
                reset_clicked = st.form_submit_button("Reset password", type="primary", width="stretch")
            if reset_clicked:
                try:
                    reset_user = auth.reset_password(forgot_user, forgot_code, forgot_pass)
                    st.session_state.new_recovery_code = reset_user.pop("recovery_code")  # the old code is dead
                    start_login(reset_user)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
        st.caption("Your chats and files are private to your account.")


def render_recovery_code_screen(code: str) -> None:
    """Shown once after signup / reset / new code. Nothing else works until the user confirms."""
    _, middle, _ = st.columns([1, 1.3, 1])
    with middle:
        page_header("Save your recovery code",
                    "You need this code to reset a forgotten password. It is shown only once, "
                    "so keep it in a password manager.")
        st.code(code, language=None)
        st.download_button("Download as text file", data=f"DocMind recovery code: {code}\n",
                           file_name="docmind_recovery_code.txt", icon=":material/download:", width="stretch")
        if st.button("I've saved it", type="primary", width="stretch"):
            st.session_state.pop("new_recovery_code", None)
            st.rerun()


# ====================== sidebar: chat list ======================
@st.dialog("Rename chat")
def rename_dialog(chat_id: int, title: str) -> None:
    new_title = st.text_input("Chat name", value=title, max_chars=60)
    if st.button("Save", type="primary"):
        db.rename_chat(chat_id, st.session_state.user["id"], new_title.strip() or title)
        st.rerun()


def chat_row(chat: dict, active: bool, user_id: int) -> None:
    """One line in Pinned / Recents: open the chat, or use its "..." menu (pin, rename, export, delete)."""
    chat_id = chat["id"]
    if st.session_state.get("confirm_delete") == chat_id:  # second click: ask before deleting
        st.caption(f"Delete “{md_escape(shorten(chat['title'], 28))}”?")
        yes, no = st.columns(2)
        if yes.button("Delete", key=f"yes_{chat_id}", type="primary", width="stretch"):
            db.delete_chat(chat_id, user_id)
            shutil.rmtree(index_folder(user_id, chat_id), ignore_errors=True)  # remove saved index too
            if st.session_state.chat_id == chat_id:
                new_chat()
            st.session_state.confirm_delete = None
            st.rerun()
        if no.button("Cancel", key=f"no_{chat_id}", width="stretch"):
            st.session_state.confirm_delete = None
            st.rerun()
        return
    with st.container(horizontal=True, vertical_alignment="center", gap="xxsmall", wrap=False, key=f"row_{chat_id}" + ("_on" if active else "")):
        if st.button(shorten(chat["title"], 28), key=f"open_{chat_id}", width="stretch",
                     type="secondary" if active else "tertiary"):
            open_chat(chat_id)
            st.rerun()
        with st.popover("", icon=":material/more_vert:", type="tertiary", key=f"menu_{chat_id}"):
            if st.button("Unpin" if chat["pinned"] else "Pin", key=f"pin_{chat_id}", type="tertiary", width="stretch",
                         icon=":material/keep_off:" if chat["pinned"] else ":material/keep:"):
                db.set_pinned(chat_id, user_id, not chat["pinned"])
                st.rerun()
            if st.button("Rename", key=f"ren_{chat_id}", type="tertiary", icon=":material/edit:", width="stretch"):
                rename_dialog(chat_id, chat["title"])
            if active and st.session_state.messages:
                st.download_button("Export", data=chat_to_markdown(chat["title"], st.session_state.messages),
                                   file_name="docmind_chat.md", mime="text/markdown", type="tertiary",
                                   icon=":material/download:", key=f"exp_{chat_id}", width="stretch")
            if st.button("Delete", key=f"del_{chat_id}", type="tertiary", icon=":material/delete:", width="stretch"):
                st.session_state.confirm_delete = chat_id
                st.rerun()


def delete_all_chats(user_id: int) -> int:
    """Delete every chat, its messages, its index and its stored files. Returns how many."""
    chats = db.list_chats(user_id, limit=100_000)
    for item in chats:
        db.delete_chat(item["id"], user_id)
        shutil.rmtree(index_folder(user_id, item["id"]), ignore_errors=True)
    return len(chats)


DEFAULT_PREFS = {"hybrid": True, "rerank": True, "memory": True, "top_k": config.FINAL_K,
                 "ocr": ocr.is_available(), "describe": False}  # reading options for new files


@st.dialog("Settings", width="medium")
def settings_dialog() -> None:
    """Account, security and privacy live here, away from the chat."""
    user = st.session_state.user
    user_id = user["id"]
    prefs = st.session_state.prefs
    general, account, security, privacy = st.tabs(["General", "Account", "Security", "Privacy"])

    with general:
        st.markdown("**Search**")
        prefs["hybrid"] = st.toggle("Hybrid search", value=prefs["hybrid"], key="pref_hybrid",
                                    help="Combines keyword (BM25) and meaning (vector) search.")
        prefs["rerank"] = st.toggle("Re-rank results", value=prefs["rerank"], key="pref_rerank",
                                    help="A cross-encoder puts the most relevant passage first.")
        prefs["memory"] = st.toggle("Chat memory", value=prefs["memory"], key="pref_memory",
                                    help="Follow-up questions use the earlier ones for context.")
        prefs["top_k"] = st.slider("Passages per answer", 1, 8, prefs["top_k"], key="pref_top_k")
        st.caption(f"Answers are written by {md_escape(st.session_state.llm.model)} on Groq. "
                   "Change the model under the message box.")

    with account:
        st.text_input("Username", value=user["username"], disabled=True)
        st.caption(f"{PLAN}. Usernames can't be changed.")
        if st.button("Sign out", icon=":material/logout:"):
            logout()
            st.rerun()

    with security:
        st.markdown("**Change password**")
        with st.form("change_password_form", clear_on_submit=True, border=False):
            old_pass = st.text_input("Current password", type="password")
            new_pass = st.text_input("New password", type="password", help="At least 8 characters.")
            change_clicked = st.form_submit_button("Update password")
        if change_clicked:
            try:
                auth.change_password(user_id, old_pass, new_pass)
                start_login(user)  # old sign-ins were removed, so issue a fresh one for this browser
                st.session_state.flash = "Password updated. Other devices were signed out."
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        st.divider()
        st.markdown("**Recovery code**")
        st.caption("Lets you reset a forgotten password. A new code replaces the old one.")
        with st.form("new_code_form", clear_on_submit=True, border=False):
            code_pass = st.text_input("Password", type="password", key="code_pass")
            code_clicked = st.form_submit_button("Create new code")
        if code_clicked:
            try:
                st.session_state.new_recovery_code = auth.regenerate_recovery_code(user_id, code_pass)
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        st.divider()
        st.markdown("**Sessions**")
        st.caption("Sign out everywhere except this browser.")
        if st.button("Sign out of other devices"):
            db.delete_user_sessions(user_id)
            start_login(user)
            st.session_state.flash = "Signed out of all other devices."
            st.rerun()

    with privacy:
        st.markdown("**What DocMind stores**")
        st.caption("Your username, a salted hash of your password, your chats, and the files you upload "
                   "with their search index. Only your account can open them. To write an answer, your "
                   "question and the matching passages are sent to Groq.")
        st.divider()
        st.markdown("**Delete all chats**")
        st.caption("Removes every chat, its messages and its uploaded files. This can't be undone.")
        sure = st.checkbox("I understand", key="confirm_wipe")
        if st.button("Delete all chats", type="primary", disabled=not sure):
            count = delete_all_chats(user_id)
            new_chat()
            st.session_state.flash = f"Deleted {count} chat{'s' if count != 1 else ''}."
            st.rerun()


# ====================== START ======================
CSS = (Path(__file__).parent / "assets" / "docmind.css").read_text(encoding="utf-8")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)  # every screen, sign-in included: orange buttons, panels, motion

db.init_db()  # creates data/docmind.db and tables on first run
saved_token = cookies.sync()  # saves/clears the sign-in token in the browser, returns the saved one

if st.session_state.get("user") is None and saved_token:  # new tab or refresh: the saved sign-in still works?
    st.session_state.user = auth.user_from_token(saved_token)

if st.session_state.get("user") is None:  # still not signed in
    if saved_token is None and not st.session_state.get("_waited_for_browser"):
        st.session_state._waited_for_browser = True  # the browser answers in a moment; avoid flashing the form
        st.caption("Loading...")
        st.stop()
    render_auth()
    st.stop()

if st.session_state.get("new_recovery_code"):  # must see the code before using the app
    render_recovery_code_screen(st.session_state.new_recovery_code)
    st.stop()


def secret_groq_key() -> str:
    """GROQ_API_KEY from Streamlit secrets, read on every run so a newly saved secret works without a restart."""
    try:
        return str(st.secrets.get("GROQ_API_KEY", "") or "")
    except Exception:  # no secrets file (local runs use .env)
        return ""


api_key = config.GROQ_API_KEY or secret_groq_key() or st.session_state.get("visitor_groq_key", "")
if not api_key:  # no server key (e.g. public demo) -> let the visitor use their own
    st.info("This demo runs on Groq. Add your own free API key to continue.", icon=":material/key:")
    with st.form("groq_key"):
        entered = st.text_input(
            "Groq API key", type="password",
            help="Get one free at console.groq.com. It stays in this browser session and is never saved.",
        )
        if st.form_submit_button("Continue", type="primary") and entered.strip():
            st.session_state.visitor_groq_key = entered.strip()
            st.rerun()
    st.stop()

if "embedder" not in st.session_state:  # models are cached globally, we just keep handy references
    st.session_state.embedder, st.session_state.reranker = load_models()
    st.session_state.llm = LLM(api_key, config.LLM_MODEL)  # per session: the key may be the visitor's
if "pipeline" not in st.session_state:  # first run after login -> blank chat
    new_chat()

user = st.session_state.user
user_id = user["id"]
pipeline: RAGPipeline = st.session_state.pipeline
if "prefs" not in st.session_state:
    st.session_state.prefs = dict(DEFAULT_PREFS)
prefs = st.session_state.prefs
for pref_key, pref_value in DEFAULT_PREFS.items():  # sessions from before a setting existed
    prefs.setdefault(pref_key, pref_value)
use_hybrid, use_rerank, use_memory, top_k = prefs["hybrid"], prefs["rerank"], prefs["memory"], prefs["top_k"]
mode = ("Hybrid" if use_hybrid else "Vector") + (" + re-rank" if use_rerank else "")
flash = st.session_state.pop("flash", None)
if flash:
    st.toast(flash, icon=":material/check_circle:")

# ====================== sidebar: logo, chats, this chat's documents, account ======================
with st.sidebar:
    st.html(f'<div class="brand">{WORDMARK}</div>')
    if st.button("New chat", width="stretch", key="new_chat", type="primary"):
        new_chat()
        st.rerun()

    chats = db.list_chats(user_id)
    pinned = [c for c in chats if c["pinned"]]
    recent = [c for c in chats if not c["pinned"]]
    with st.container(key="chat_list"):
        if pinned:
            st.html('<p class="side-label">Pinned</p>')
            for item in pinned:
                chat_row(item, item["id"] == st.session_state.chat_id, user_id)
        st.html('<p class="side-label">Chats</p>')
        if not recent and not pinned:
            st.caption("Your chats will appear here.")
        for item in recent:
            chat_row(item, item["id"] == st.session_state.chat_id, user_id)

    render_sidebar_documents(pipeline, st.session_state.chat_id)

    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="account"):
        name = user["username"]
        st.html(f'<div class="who"><span class="who-text"><b>{html.escape(name)}</b>'
                f'<small>{PLAN}</small></span></div>')
        if st.button("", icon=":material/settings:", type="tertiary", key="open_settings", help="Settings"):
            settings_dialog()

# ====================== main: title, the numbered log of questions, the message box ======================
messages = st.session_state.messages
chat_id_now = st.session_state.chat_id
title = next((c["title"] for c in chats if c["id"] == chat_id_now), DEFAULT_TITLE)
asked = sum(1 for m in messages if m["role"] == "user")
cited_total = sum(len(cited_numbers(m["content"], m.get("sources", []))) for m in messages if m["role"] == "assistant")
used_now = (st.session_state.get("context_usage") or {}).get(chat_id_now)

with st.container(horizontal=True, vertical_alignment="bottom", gap="medium", key="page_head"):
    summary = (f"{asked} question{'s' if asked != 1 else ''}, {cited_total} passage{'s' if cited_total != 1 else ''} cited"
               if messages else ("Ready for your first question" if pipeline.is_ready else "Add a file to start"))
    if messages and used_now:  # tokens the last answer sent to the model
        summary += f", {used_now['prompt_tokens']:,} tokens used"
    st.html(f'<div class="head"><h1>{html.escape(title)}</h1><p>{html.escape(summary)}</p></div>')
    st.space("stretch")
    if messages:
        st.download_button("Export as Markdown", data=chat_to_markdown(title, messages), file_name="docmind_chat.md",
                           mime="text/markdown", key="export_md")

chat_area = st.container(key="conversation")
log_area = chat_area  # where a new question shows while it is answered
with chat_area:
    if not messages and not pipeline.is_ready:
        welcome()
    if messages:
        if st.session_state.pop("go_chat", False):  # a new answer just arrived: show it in the Chat tab
            st.session_state.view_tab = CHAT_TAB
        chat_tab, sources_tab = st.tabs([CHAT_TAB, SOURCES_TAB], key="view_tab", on_change="rerun")
        focus = st.session_state.get("source_focus")
        rows = []  # (number, question index, answer index or None, asked by voice)
        for index, message in enumerate(messages):  # each question with the answer that follows it
            if message["role"] == "user":
                answer_index = index + 1 if index + 1 < len(messages) and messages[index + 1]["role"] == "assistant" else None
                rows.append((len(rows) + 1, index, answer_index, (chat_id_now, index) in st.session_state.get("voice_msgs", set())))
        if chat_tab.open is not False:  # the conversation: questions and answers, sources only as references
            log_area = chat_tab
            with chat_tab, st.container(key="log"):
                st.html('<div class="log-head two"><span>#</span><span>Question and answer</span></div>')
                for number, index, answer_index, spoken_q in rows:
                    num_col, qa_col = row_columns(f"row_q{index}", with_evidence=False)
                    num_col.html(f'<span class="idx">{number}</span>')
                    with qa_col:
                        render_question(messages[index]["content"], spoken_q)
                        if answer_index is not None:
                            render_answer_text(messages[answer_index], answer_index)
                            render_references(messages[answer_index], answer_index)
        if sources_tab.open:  # every answer's passages, quoted and highlighted, with the page one click away
            with sources_tab, st.container(key="sources_log"):
                st.html('<div class="log-head"><span>#</span><span>Question</span>'
                        '<span>What the documents say</span></div>')
                for number, index, answer_index, spoken_q in rows:
                    if answer_index is None:
                        continue
                    num_col, q_col, ev_col = row_columns(f"row_s{index}" + ("_focus" if focus == answer_index else ""))
                    num_col.html(f'<span class="idx">{number}</span>')
                    with q_col:
                        render_question(messages[index]["content"], spoken_q)
                        st.caption(md_escape(shorten(re.sub(r"\s*\[\d+\]|\*\*|__|`|^#+\s*", "", messages[answer_index]["content"]), 180)))
                    with ev_col:
                        render_evidence(messages[answer_index], answer_index)
    if pipeline.is_ready and not messages:  # empty chat with files -> offer starters
        with st.container(key="starters"):
            st.caption("Try asking")
            with st.container(horizontal=True, gap="small"):
                for suggestion in SUGGESTIONS:
                    if st.button(suggestion, icon=":material/arrow_outward:", icon_position="right"):
                        st.session_state.pending_question = suggestion  # picked up on the next run
                        st.rerun()
submitted = render_composer(chat_id_now, pipeline.is_ready, asked + 1)


# ----- Jarvis: a spoken clip from voice mode is transcribed here, then answered like any other question -----
def jarvis_update(status: str, **fields) -> None:
    """Tell the Jarvis view what to show and say next (a new turn number makes it act once)."""
    jv = st.session_state.jarvis_view
    jv.update(fields, status=status, turn=jv.get("turn", 0) + 1)


if st.session_state.get("jarvis_open"):
    jv_state = st.session_state.setdefault("jarvis_view", {"turn": 0, "status": "idle"})
    voice_event = JARVIS(data=jv_state, key="jarvis", height=1,
                         on_utterance_change=lambda: None, on_end_change=lambda: None)
    if voice_event.end:
        st.session_state.jarvis_open = False
        st.rerun()
    utterance = voice_event.utterance
    if utterance and utterance.get("id") != jv_state.get("last_id"):
        jv_state["last_id"] = utterance.get("id")
        clip = clip_from_event(utterance)
        if not pipeline.is_ready:
            jarvis_update("error", error="Add a file to this chat first, then ask.")
            st.rerun()
        try:
            heard = voice.transcribe(st.session_state.llm.client, clip, "voice.wav") if clip else ""
        except Exception as error:  # API problem: say it in the voice view, keep listening
            jarvis_update("error", error=friendly_error(error))
            st.rerun()
        if not heard:
            jarvis_update("not_heard")
            st.rerun()
        if is_stop_command(heard):  # "stop" while it spoke: it already went quiet, so just listen again
            jarvis_update("stopped")
            st.rerun()
        jarvis_update("heard", heard=heard)  # the transcript shows at once; the answer follows
        st.session_state.pending_question = heard
        st.session_state.pending_voice = True
        st.rerun()


# ----- a spoken question: Whisper turns it into text, shown as the user's message -----
spoken = getattr(submitted, "audio", None) if submitted else None
transcript = ""
if spoken is not None:
    with chat_area:
        with st.spinner("Transcribing..."):
            try:
                transcript = voice.transcribe(st.session_state.llm.client, spoken.getvalue(), spoken.name or "question.wav")
            except Exception as error:  # API problem: say so, keep the chat usable
                st.error(friendly_error(error), icon=":material/error:")
                st.stop()
    if not transcript:
        st.toast("I didn't hear a question. Check that the right microphone is on, then speak a little closer.",
                 icon=":material/mic_off:")

# ----- new files: from the + in the message box, or the upload and link boxes in the Documents panel -----
attached = list(submitted.files) if submitted and getattr(submitted, "files", None) else []
uploaded = st.session_state.pop("pending_uploads", None) or []
link = st.session_state.pop("pending_link", None)
if attached or uploaded or link:
    with chat_area:
        with st.spinner("Reading your files..." + (" Scans and images take a little longer."
                                                   if prefs["ocr"] else "")):
            try:
                files = [(f.name, f.getvalue()) for f in attached] + uploaded
                if link:
                    files.append(fetch_url(link))  # public sites only
                add_files_to_chat(files)
            except ValueError as error:  # friendly message instead of a crash
                st.error(str(error), icon=":material/error:")
                st.stop()
    typed = (submitted.text or "").strip() if submitted else ""
    if typed or transcript:
        st.session_state.pending_question = typed or transcript  # ask it once the files are in
        st.session_state.pending_voice = bool(transcript and not typed)
    st.rerun()

typed = (getattr(submitted, "text", submitted) or "").strip() if submitted else ""
question = st.session_state.pop("pending_question", None) or typed or transcript  # suggestion, typed, then spoken
asked_by_voice = st.session_state.pop("pending_voice", False) or bool(transcript and question == transcript)
if question and not pipeline.is_ready:
    st.toast("Attach a file first: use the + in the message box.", icon=":material/attach_file:")
    question = None

if question and st.session_state.chat_id:
    chat_id = st.session_state.chat_id
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages] if use_memory else []
    scope = search_scope(pipeline, chat_id)
    scope_kwargs = {"sources": scope} if scope else {}  # only passed when files were unticked
    st.session_state.go_chat = True  # after the answer, the Chat tab opens on it
    with log_area:
        num_col, qa_col = row_columns("row_new", with_evidence=False)  # the new question shows at once
        num_col.html(f'<span class="idx">{asked + 1}</span>')
        with qa_col:
            render_question(question, asked_by_voice)
            with st.spinner("Searching your files..."):
                try:
                    result = pipeline.ask(question, use_hybrid, use_rerank, top_k, history, **scope_kwargs)
                except Exception as error:  # API key, rate limit, network... show it, keep the chat usable
                    st.error(friendly_error(error), icon=":material/error:")
                    if asked_by_voice and st.session_state.get("jarvis_open"):
                        jarvis_update("error", error=friendly_error(error))
                        st.rerun()
                    st.stop()  # nothing is saved, so the user can simply ask again
    if not st.session_state.messages:  # first question names the chat
        db.rename_chat(chat_id, user_id, shorten(question, 40))
    db.add_message(chat_id, user_id, "user", question)
    if asked_by_voice:  # remembered for this session, so the bubble keeps its "Spoken" tag
        st.session_state.setdefault("voice_msgs", set()).add((chat_id, len(st.session_state.messages)))
    st.session_state.messages.append({"role": "user", "content": question})
    meta = (f"{result['total_ms'] / 1000:.1f} s total · retrieval {result['retrieve_ms']:.0f} ms · {mode} · "
            f"{short_model(st.session_state.llm.model)}")
    if scope:
        meta += f" · searched {len(scope)} of {len(pipeline.file_names)} files"
    searched = result["search_query"]
    db.add_message(chat_id, user_id, "assistant", result["answer"], result["sources"], meta, searched)
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"],
         "meta": meta, "searched": searched}
    )
    usage = getattr(st.session_state.llm, "last_usage", None)  # tokens the model saw for this answer
    if usage:
        st.session_state.setdefault("context_usage", {})[chat_id] = usage
    if asked_by_voice or st.session_state.get("read_aloud"):  # talk back: spoken question -> spoken answer
        if asked_by_voice and st.session_state.get("jarvis_open"):  # Jarvis reads it aloud and listens again
            sources = result["sources"]
            cited = cited_numbers(result["answer"], sources)
            first = sources[cited[0] - 1] if cited else None
            jarvis_update("answer", answer=voice.speech_text(result["answer"]), speak=voice.speech_text(result["answer"]),
                          source=f"{first['source']}, page {first['page']}" if first else "")
        else:
            queue_speech(len(st.session_state.messages) - 1, result["answer"])
    st.rerun()  # redraw so the sidebar (recent order) and the documents panel update
