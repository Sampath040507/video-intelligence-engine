"""
GVideoRAGAssistant: Streamlit frontend (app.py)
=================================================

A thin UI layer over the existing backend. No backend logic is re-implemented:

    main.run_pipeline(source)                -> full processing pipeline
    core.rag_engine.ask_question(chain, q)   -> Q&A against the RAG chain

How sources reach the backend
-----------------------------
* YouTube URL   -> passed to run_pipeline() unchanged. process_input() detects the
                   http(s):// prefix and downloads the audio with yt-dlp.
* Uploaded file -> process_input() needs a real path on disk (convert_to_wav() writes
                   "<name>_converted.wav" next to the input). The upload is saved to
                   downloads/uploads/ first, and that path is passed to run_pipeline().

Launch from the project root (with your virtual environment active):

    streamlit run app.py
"""

from __future__ import annotations

import glob
import html
import inspect
import io
import os
import re
import sys
import threading
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# 1. Environment and paths
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

# The backend uses relative paths ("downloads", "RAG_VA_vector_db"), so make sure
# they resolve inside the project no matter where Streamlit was launched from.
os.chdir(BASE_DIR)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Load .env BEFORE importing backend modules (API clients may read keys at import).
from dotenv import load_dotenv  # noqa: E402

load_dotenv(BASE_DIR / ".env")

# Must be the first Streamlit command.
st.set_page_config(
    page_title="GVideoRAG Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# 2. Backend import (once per process; Python caches modules across reruns)
# ──────────────────────────────────────────────────────────────────────────────
BACKEND_IMPORT_ERROR: str | None = None
try:
    from main import run_pipeline  # noqa: E402
    from core.rag_engine import ask_question  # noqa: E402
except Exception:  # surfaced in the UI instead of crashing the app
    run_pipeline = None
    ask_question = None
    BACKEND_IMPORT_ERROR = traceback.format_exc()

# ──────────────────────────────────────────────────────────────────────────────
# 3. Constants
# ──────────────────────────────────────────────────────────────────────────────
UPLOAD_DIR = BASE_DIR / "downloads" / "uploads"
AUDIO_FORMATS = ["mp3", "wav", "m4a", "aac", "flac", "ogg", "wma"]
VIDEO_FORMATS = ["mp4", "mkv", "mov", "avi", "webm"]
ACCEPTED_FORMATS = AUDIO_FORMATS + VIDEO_FORMATS
WORDS_PER_MINUTE = 150  # average speaking rate, used for the length estimate

PAGES = ["📊 Dashboard", "💬 Chat", "📝 Transcript", "⬇️ Export"]
AVATARS = {"user": "🧑", "assistant": "🤖"}
SUGGESTED_QUESTIONS = [
    "What were the main topics discussed?",
    "Who is responsible for each action item?",
    "Were any deadlines or dates mentioned?",
]

# Session-state keys owned by the app (widget keys are managed by Streamlit).
SESSION_DEFAULTS: dict = {
    "results": None,           # dict returned by run_pipeline(), incl. rag_chain
    "source_label": None,      # human-readable source name
    "source_kind": None,       # "YouTube" | "Upload"
    "source_sig": None,        # signature used to skip re-processing the same source
    "processed_at": None,      # timestamp string
    "elapsed_s": None,         # processing time in seconds
    "chat_history": [],        # [{"role": "user"|"assistant", "content": str}]
    "pending_question": None,  # question queued by a suggestion button
    "goto_dashboard": False,   # switch to the dashboard after a new analysis
}


def _full_width(widget) -> dict:
    """Return the 'full width' keyword this Streamlit version understands."""
    try:
        params = inspect.signature(widget).parameters
    except (TypeError, ValueError):
        return {"use_container_width": True}
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


BTN_FULL = _full_width(st.button)
DL_FULL = _full_width(st.download_button)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Session state
# ──────────────────────────────────────────────────────────────────────────────
def init_session_state() -> None:
    """Create missing keys. Runs on every rerun, never overwrites existing state."""
    for key, default in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(default) if isinstance(default, list) else default
    if "page" not in st.session_state:
        st.session_state.page = PAGES[0]
    # Navigation changes must happen before the nav widget is drawn.
    if st.session_state.goto_dashboard:
        st.session_state.page = PAGES[0]
        st.session_state.goto_dashboard = False


def reset_session() -> None:
    """'Start over' callback: drop results, RAG chain and chat history."""
    for key, default in SESSION_DEFAULTS.items():
        st.session_state[key] = list(default) if isinstance(default, list) else default
    st.session_state.page = PAGES[0]
    st.session_state.yt_url = ""


def clear_chat() -> None:
    st.session_state.chat_history = []
    st.session_state.pending_question = None


def queue_question(question: str) -> None:
    st.session_state.pending_question = question


# ──────────────────────────────────────────────────────────────────────────────
# 5. Helpers: normalising backend outputs (str, list or dict are all handled)
# ──────────────────────────────────────────────────────────────────────────────
_BULLET_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:[-*•▪◦‣]+|\d+[.)]|\[[ xX]?\])?\s*")


def to_text(value) -> str:
    """Convert any backend return value into display text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return "; ".join(f"{k}: {to_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return "\n".join(f"- {to_text(v)}" for v in value)
    content = getattr(value, "content", None)  # e.g. LangChain message objects
    if isinstance(content, str):
        return content.strip()
    return str(value).strip()


def to_items(value) -> list[str]:
    """Turn an extractor result (list or bullet-style string) into clean items."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        raw = [to_text(v) for v in value]
    elif isinstance(value, dict):
        raw = [f"{k}: {to_text(v)}" for k, v in value.items()]
    else:
        raw = to_text(value).splitlines()
    items = []
    for line in raw:
        cleaned = _BULLET_RE.sub("", line.replace("\n", " ")).strip()
        if cleaned:
            items.append(cleaned)
    return items


def answer_text(response) -> str:
    """Extract the answer from whatever ask_question() returns."""
    if isinstance(response, dict):
        for key in ("answer", "result", "output", "response", "text"):
            if response.get(key):
                return to_text(response[key])
    return to_text(response) or "_The assistant returned an empty response._"


def clean_title(value) -> str:
    title = to_text(value)
    title = re.sub(r"^\s*title\s*:\s*", "", title, flags=re.I).strip().strip("\"'*# ").strip()
    return title or "Untitled session"


def slugify(text: str, fallback: str = "meeting") -> str:
    slug = re.sub(r"[^\w\s-]", "", text or "").strip().lower()
    slug = re.sub(r"[\s_-]+", "_", slug)[:60].strip("_")
    return slug or fallback


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs}s" if minutes else f"{secs}s"


def numbered(items: list[str], empty: str = "None identified.") -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1)) or empty


# ──────────────────────────────────────────────────────────────────────────────
# 6. Uploaded-file handling
# ──────────────────────────────────────────────────────────────────────────────
def save_uploaded_file(uploaded) -> Path:
    """Persist a Streamlit upload to downloads/uploads/ so the backend gets a path.

    The original extension is kept so FFmpeg/pydub can detect the format.
    A timestamp prefix keeps repeated uploads of the same name apart.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original = Path(uploaded.name)
    dest = UPLOAD_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{slugify(original.stem, 'upload')}{original.suffix.lower()}"
    with open(dest, "wb") as fh:
        fh.write(uploaded.getbuffer())
    return dest


def cleanup_upload_artifacts(upload_path: Path) -> None:
    """Delete the saved upload and the files audio_processor derives from it.

    Mirrors the naming in utils/audio_processor.py:
        convert_to_wav(): <stem>_converted.wav
        chunk_audio():    <stem>_converted.wav_chunk_<n>.wav
    Safe to call after run_pipeline() returns, because transcription is done by then.
    """
    converted = Path(os.path.splitext(str(upload_path))[0] + "_converted.wav")
    chunks = glob.glob(glob.escape(str(converted)) + "_chunk_*.wav")
    for path in [upload_path, converted, *map(Path, chunks)]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # e.g. still locked on Windows; harmless to leave behind


# ──────────────────────────────────────────────────────────────────────────────
# 7. Live progress: mirror the backend's print() output into st.status
# ──────────────────────────────────────────────────────────────────────────────
class StatusStream(io.TextIOBase):
    """A stdout replacement that echoes to the terminal and to an st.status box.

    run_pipeline() reports progress with print() ("Detected YouTube URL...",
    "Chunking audio..."). Capturing it gives real step-by-step status without
    duplicating any pipeline logic. Output from worker threads is only echoed
    to the terminal, since Streamlit calls must come from the script thread.
    """

    def __init__(self, status, terminal):
        super().__init__()
        self._status = status
        self._terminal = terminal
        self._buffer = ""
        self._owner = threading.get_ident()

    def writable(self) -> bool:
        return True

    def write(self, text) -> int:
        text = text if isinstance(text, str) else str(text)
        try:
            if self._terminal:
                self._terminal.write(text)
        except Exception:
            pass
        if threading.get_ident() == self._owner:
            self._buffer += text
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._emit(line)
        return len(text)

    def flush(self) -> None:
        try:
            if self._terminal:
                self._terminal.flush()
        except Exception:
            pass

    def flush_pending(self) -> None:
        if self._buffer:
            self._emit(self._buffer)
            self._buffer = ""

    def _emit(self, line: str) -> None:
        line = line.split("\r")[-1].strip()  # ignore carriage-return progress bars
        if not line:
            return
        if len(line) > 180:
            line = line[:177] + "…"
        self._status.update(label=line)
        self._status.text(f"› {line}")


def friendly_error(exc: Exception) -> str:
    """Translate common failures into actionable messages."""
    name = type(exc).__name__
    msg = str(exc) or name
    low = msg.lower()
    if "ffmpeg" in low or "ffprobe" in low:
        return "FFmpeg could not be found or failed to run. Install FFmpeg, add it to your PATH, restart the terminal and try again."
    if name == "DownloadError" or "unable to extract" in low or "video unavailable" in low:
        return f"The video could not be downloaded. Check that the URL is correct and the video is public.\n\nDetails: {msg}"
    if "api key" in low or "api_key" in low or "authentication" in low or "unauthorized" in low:
        return "Authentication with the AI provider failed. Check the API key in your .env file."
    if "rate limit" in low or "ratelimit" in low or "429" in low:
        return "The AI provider's rate limit was reached. Wait a moment and try again."
    if isinstance(exc, FileNotFoundError):
        hint = " On Windows, WinError 2 here usually means FFmpeg is missing from PATH." if "winerror 2" in low else ""
        return f"A required file or program was not found: {msg}.{hint}"
    return f"{name}: {msg}"


# ──────────────────────────────────────────────────────────────────────────────
# 8. Processing
# ──────────────────────────────────────────────────────────────────────────────
def run_processing(job: dict) -> None:
    """Run the backend pipeline for one source and store the results.

    Only called when the user clicks Analyze, so ordinary reruns (typing in chat,
    switching pages) never re-run the pipeline or rebuild the RAG chain.
    """
    error: tuple[str, str] | None = None
    results = None
    temp_path: Path | None = None
    started = time.perf_counter()

    with st.status(f"Analyzing {job['label']}…", expanded=True) as status:
        try:
            source = job["source"]
            if job.get("uploaded") is not None:
                status.text("› Saving uploaded file…")
                temp_path = save_uploaded_file(job["uploaded"])
                source = str(temp_path)

            stream = StatusStream(status, sys.stdout)
            with redirect_stdout(stream):
                results = run_pipeline(source)
            stream.flush_pending()

            if not isinstance(results, dict):
                raise TypeError(f"run_pipeline() returned {type(results).__name__}, expected dict.")
        except Exception as exc:
            error = (friendly_error(exc), traceback.format_exc())
        finally:
            if temp_path is not None and job.get("cleanup", True):
                cleanup_upload_artifacts(temp_path)

        elapsed = time.perf_counter() - started
        if error:
            status.update(label="Analysis failed", state="error", expanded=False)
        else:
            status.update(label=f"Analysis complete in {format_duration(elapsed)}", state="complete", expanded=False)

    if error:
        st.error(error[0], icon="🚫")
        with st.expander("Technical details"):
            st.code(error[1], language="text")
        return  # previous results (if any) are kept

    # New source: replace results and start a fresh conversation.
    st.session_state.results = results
    st.session_state.source_label = job["label"]
    st.session_state.source_kind = job["kind"]
    st.session_state.source_sig = job["sig"]
    st.session_state.processed_at = datetime.now().strftime("%d %b %Y, %H:%M")
    st.session_state.elapsed_s = elapsed
    st.session_state.chat_history = []
    st.session_state.pending_question = None
    st.session_state.goto_dashboard = True
    st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# 9. Styling
# ──────────────────────────────────────────────────────────────────────────────
def inject_css() -> None:
    """Light-touch styling that works with both light and dark Streamlit themes."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --gv-accent: #6366F1;
    --gv-border: rgba(128, 128, 128, 0.22);
}
.stApp { font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }
footer { visibility: hidden; }

/* Sidebar brand */
.gv-brand { display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1.2rem 0; }
.gv-logo { font-size: 1.6rem; width: 2.6rem; height: 2.6rem; border-radius: 12px;
           display: flex; align-items: center; justify-content: center;
           background: rgba(99, 102, 241, .14); }
.gv-brand-name { font-weight: 700; font-size: 1.05rem; line-height: 1.2; }
.gv-brand-sub { font-size: .78rem; opacity: .65; }
.gv-sb-label { font-size: .72rem; font-weight: 600; letter-spacing: .08em;
               text-transform: uppercase; opacity: .6; margin: .8rem 0 .3rem 0; }

/* Hero / title cards */
.gv-hero { border: 1px solid var(--gv-border); border-radius: 16px; padding: 1.8rem 2rem;
           margin-bottom: 1.4rem;
           background: linear-gradient(135deg, rgba(99,102,241,.10) 0%, rgba(14,165,233,.05) 100%); }
.gv-eyebrow { font-size: .74rem; font-weight: 600; letter-spacing: .08em;
              text-transform: uppercase; color: var(--gv-accent); }
.gv-title { font-size: 1.9rem; font-weight: 700; line-height: 1.25; margin: .35rem 0 .5rem 0;
            letter-spacing: -0.01em; }
.gv-title-sm { font-size: 1.55rem; }
.gv-sub { opacity: .75; font-size: 1rem; margin: 0; }
.gv-meta { font-size: .85rem; opacity: .68; }

/* Section headers */
.gv-section { margin: .4rem 0 .9rem 0; }
.gv-section-title { font-size: 1.25rem; font-weight: 650; }
.gv-section-sub { font-size: .9rem; opacity: .68; }

/* Feature / step cards */
.gv-card { border: 1px solid var(--gv-border); border-radius: 14px; padding: 1.1rem 1.2rem;
           height: 100%; }
.gv-card-icon { font-size: 1.35rem; }
.gv-card-title { font-weight: 600; margin: .45rem 0 .25rem 0; }
.gv-card-text { opacity: .72; font-size: .9rem; }
.gv-step { display: inline-flex; align-items: center; justify-content: center;
           width: 1.7rem; height: 1.7rem; border-radius: 999px; font-size: .8rem;
           font-weight: 700; background: rgba(99,102,241,.14); color: var(--gv-accent); }

/* Metrics */
[data-testid="stMetric"] { border: 1px solid var(--gv-border); border-radius: 12px;
                           padding: .8rem 1rem; }

/* Transcript */
.gv-transcript { max-height: 540px; overflow-y: auto; white-space: pre-wrap;
                 line-height: 1.75; font-size: .95rem; padding-right: .6rem; }
.gv-snippet { border-left: 3px solid var(--gv-accent); padding: .35rem .8rem;
              margin: .45rem 0; font-size: .9rem; }
.gv-snippet mark { background: rgba(250, 204, 21, .45); color: inherit;
                   padding: 0 .1rem; border-radius: 3px; }
</style>
""",
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="gv-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="gv-section"><div class="gv-section-title">{html.escape(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# 10. Sidebar: input + navigation
# ──────────────────────────────────────────────────────────────────────────────
def render_sidebar() -> dict | None:
    """Draw the sidebar. Returns a processing job when Analyze is clicked."""
    job = None
    has_results = st.session_state.results is not None

    with st.sidebar:
        st.markdown(
            """<div class="gv-brand"><div class="gv-logo">🎙️</div><div>
               <div class="gv-brand-name">GVideoRAG</div>
               <div class="gv-brand-sub">AI Video &amp; Meeting Assistant</div></div></div>""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="gv-sb-label">New analysis</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Input source",
            ["🔗 YouTube URL", "📁 Upload file"],
            key="input_mode",
            horizontal=True,
            label_visibility="collapsed",
        )

        url, uploaded, cleanup = "", None, True
        if mode.startswith("🔗"):
            url = st.text_input(
                "YouTube URL",
                key="yt_url",
                placeholder="https://www.youtube.com/watch?v=…",
            )
            st.caption("Paste a public video link. The audio is downloaded automatically.")
        else:
            uploaded = st.file_uploader("Audio or video file", type=ACCEPTED_FORMATS, key="uploaded_file")
            st.caption(
                f"**Audio:** {', '.join(f.upper() for f in AUDIO_FORMATS)}  \n"
                f"**Video:** {', '.join(f.upper() for f in VIDEO_FORMATS)}"
            )
            cleanup = st.toggle(
                "Delete temporary files afterwards",
                value=True,
                key="cleanup_toggle",
                help="Removes the saved upload, its converted WAV and the audio chunks once transcription finishes.",
            )

        clicked = st.button("🚀 Analyze", type="primary", key="analyze_btn", **BTN_FULL)
        st.caption("Long recordings can take several minutes.")

        if clicked:
            job = _build_job(mode, url, uploaded, cleanup)
            if job and has_results and job["sig"] == st.session_state.source_sig:
                st.info("This source is already analyzed. Use **Start over** to run it again.")
                job = None

        if has_results:
            st.divider()
            st.markdown('<div class="gv-sb-label">Navigate</div>', unsafe_allow_html=True)
            st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")

            st.divider()
            st.markdown('<div class="gv-sb-label">Current session</div>', unsafe_allow_html=True)
            st.caption(
                f"**Source:** {st.session_state.source_label}  \n"
                f"**Type:** {st.session_state.source_kind}  \n"
                f"**Processed:** {st.session_state.processed_at}  \n"
                f"**Duration:** {format_duration(st.session_state.elapsed_s)}  \n"
                f"**Chat messages:** {len(st.session_state.chat_history)}"
            )
            st.button("↺ Start over", key="reset_btn", on_click=reset_session, **BTN_FULL)

    return job


def _build_job(mode: str, url: str, uploaded, cleanup: bool) -> dict | None:
    """Validate the sidebar input and describe what to process."""
    if mode.startswith("🔗"):
        url = (url or "").strip()
        if not url:
            st.error("Enter a YouTube URL first.")
            return None
        # Convenience: accept links pasted without a scheme.
        if url.lower().startswith(("www.", "youtube.com", "m.youtube.com", "youtu.be")):
            url = "https://" + url
        # process_input() checks the prefix case-sensitively, so require lowercase.
        if not url.startswith(("http://", "https://")):
            st.error("The URL must start with http:// or https://")
            return None
        label = url if len(url) <= 48 else url[:45] + "…"
        return {"source": url, "label": label, "kind": "YouTube", "sig": f"url::{url}"}

    if uploaded is None:
        st.error("Choose a file to upload first.")
        return None
    return {
        "source": None,  # resolved to a saved path inside run_processing()
        "uploaded": uploaded,
        "cleanup": cleanup,
        "label": uploaded.name,
        "kind": "Upload",
        "sig": f"file::{uploaded.name}::{uploaded.size}",
    }


# ──────────────────────────────────────────────────────────────────────────────
# 11. Pages
# ──────────────────────────────────────────────────────────────────────────────
def render_welcome() -> None:
    st.markdown(
        """<div class="gv-hero">
           <div class="gv-eyebrow">AI Video &amp; Meeting Assistant</div>
           <div class="gv-title">Turn recordings into answers</div>
           <p class="gv-sub">Transcribe a YouTube video or a local recording, get a summary,
           action items, decisions and open questions, then chat with the content.</p>
           </div>""",
        unsafe_allow_html=True,
    )

    features = [
        ("🧾", "Summaries", "A concise AI summary and an auto-generated title for every recording."),
        ("🎯", "Structured insights", "Action items, key decisions and open questions, extracted automatically."),
        ("💬", "Chat with your meeting", "Ask follow-up questions answered from the transcript."),
    ]
    for col, (icon, title, text) in zip(st.columns(3), features):
        with col:
            st.markdown(
                f'<div class="gv-card"><div class="gv-card-icon">{icon}</div>'
                f'<div class="gv-card-title">{title}</div><div class="gv-card-text">{text}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    section_header("How it works")
    steps = [
        ("Add a source", "Paste a YouTube link or upload a file in the sidebar."),
        ("Transcribe", "Audio is extracted, chunked and transcribed."),
        ("Analyze", "The transcript is summarized and key points are extracted."),
        ("Ask", "Open the Chat page to query the recording."),
    ]
    for i, (col, (title, text)) in enumerate(zip(st.columns(4), steps), 1):
        with col:
            st.markdown(
                f'<div class="gv-card"><span class="gv-step">{i}</span>'
                f'<div class="gv-card-title">{title}</div><div class="gv-card-text">{text}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    st.info("Start by adding a source in the sidebar, then click **Analyze**.", icon="👈")


def render_title_card(results: dict) -> None:
    title = clean_title(results.get("title"))
    meta = (
        f"{html.escape(st.session_state.source_label or '')} · "
        f"Processed {html.escape(st.session_state.processed_at or '')} · "
        f"took {format_duration(st.session_state.elapsed_s)}"
    )
    st.markdown(
        f"""<div class="gv-hero">
            <div class="gv-eyebrow">{html.escape(st.session_state.source_kind or '')} · Analysis ready</div>
            <div class="gv-title gv-title-sm">{html.escape(title)}</div>
            <div class="gv-meta">{meta}</div></div>""",
        unsafe_allow_html=True,
    )


def render_item_list(items: list[str], empty_message: str) -> None:
    with st.container(border=True):
        if items:
            st.markdown(numbered(items))
        else:
            st.caption(empty_message)


def render_dashboard(results: dict) -> None:
    render_title_card(results)

    transcript = to_text(results.get("transcript"))
    action_items = to_items(results.get("action_items"))
    decisions = to_items(results.get("key_decisions"))
    questions = to_items(results.get("open_questions"))
    words = len(transcript.split())

    cols = st.columns(5)
    cols[0].metric("Transcript words", f"{words:,}")
    cols[1].metric("Est. spoken length", f"~{max(1, round(words / WORDS_PER_MINUTE))} min")
    cols[2].metric("Action items", len(action_items))
    cols[3].metric("Key decisions", len(decisions))
    cols[4].metric("Open questions", len(questions))

    st.write("")
    with st.container(border=True):
        section_header("🧾 Summary")
        st.markdown(to_text(results.get("summary")) or "_No summary was generated._")

    st.write("")
    section_header("Insights", "Extracted from the transcript")
    tab_actions, tab_decisions, tab_questions = st.tabs(
        [
            f"✅ Action items ({len(action_items)})",
            f"🎯 Key decisions ({len(decisions)})",
            f"❓ Open questions ({len(questions)})",
        ]
    )
    with tab_actions:
        render_item_list(action_items, "No action items were identified.")
    with tab_decisions:
        render_item_list(decisions, "No key decisions were identified.")
    with tab_questions:
        render_item_list(questions, "No open questions were identified.")


def render_chat(results: dict) -> None:
    section_header("💬 Chat with your meeting", "Answers come from your RAG engine, grounded in this transcript.")

    rag_chain = results.get("rag_chain")
    if rag_chain is None:
        st.warning("No RAG chain is available for this session. Try analyzing the source again.")
        return

    # chat_input is pinned to the bottom of the page regardless of call order.
    typed = st.chat_input("Ask a question about this meeting or video…")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None
    history = st.session_state.chat_history

    top_left, top_right = st.columns([4, 1])
    with top_right:
        st.button("🗑 Clear chat", key="clear_chat_btn", on_click=clear_chat, disabled=not history, **BTN_FULL)

    if not history and not question:
        with top_left:
            st.caption("Try one of these to get started:")
        for i, (col, suggestion) in enumerate(zip(st.columns(len(SUGGESTED_QUESTIONS)), SUGGESTED_QUESTIONS)):
            with col:
                st.button(suggestion, key=f"suggest_{i}", on_click=queue_question, args=(suggestion,), **BTN_FULL)

    # Replay the conversation so far (kept across reruns in session state).
    for message in history:
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            st.markdown(message["content"])

    if question:
        history.append({"role": "user", "content": question})
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(question)

        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            with st.spinner("Searching the transcript…"):
                try:
                    # Reuses the chain built once by run_pipeline(): no re-indexing.
                    answer = answer_text(ask_question(rag_chain, question))
                except Exception as exc:
                    answer = f"⚠️ I couldn't answer that. {friendly_error(exc)}"
            st.markdown(answer)
        history.append({"role": "assistant", "content": answer})


def render_transcript(results: dict) -> None:
    transcript = to_text(results.get("transcript"))
    title = clean_title(results.get("title"))

    head_left, head_right = st.columns([3, 1])
    with head_left:
        section_header("📝 Transcript", f"{len(transcript.split()):,} words")
    with head_right:
        st.download_button(
            "⬇️ Download .txt",
            data=transcript.encode("utf-8"),
            file_name=f"{slugify(title)}_transcript.txt",
            mime="text/plain",
            key="dl_transcript_top",
            **DL_FULL,
        )

    query = st.text_input("Search transcript", placeholder="Find a word or phrase…", key="transcript_search")
    if query.strip():
        matches = list(re.finditer(re.escape(query.strip()), transcript, flags=re.I))
        st.caption(f"{len(matches)} match{'es' if len(matches) != 1 else ''} found")
        if matches:
            with st.expander("Matches", expanded=True):
                for m in matches[:25]:
                    start, end = max(0, m.start() - 90), min(len(transcript), m.end() + 90)
                    snippet = (
                        ("…" if start > 0 else "")
                        + html.escape(transcript[start:m.start()])
                        + f"<mark>{html.escape(m.group(0))}</mark>"
                        + html.escape(transcript[m.end():end])
                        + ("…" if end < len(transcript) else "")
                    )
                    st.markdown(f'<div class="gv-snippet">{snippet}</div>', unsafe_allow_html=True)
                if len(matches) > 25:
                    st.caption("Showing the first 25 matches.")

    with st.expander("📄 Full transcript", expanded=True):
        if transcript:
            st.markdown(f'<div class="gv-transcript">{html.escape(transcript)}</div>', unsafe_allow_html=True)
        else:
            st.caption("The transcript is empty.")


# ──────────────────────────────────────────────────────────────────────────────
# 12. Export
# ──────────────────────────────────────────────────────────────────────────────
def _section(title: str, body: str) -> str:
    return f"{title.upper()}\n{'-' * len(title)}\n{body.strip()}\n"


def build_exports(results: dict) -> dict[str, str]:
    """Build plain-text exports from the stored results (no backend calls)."""
    title = clean_title(results.get("title"))
    header = (
        f"{title}\n"
        f"Source: {st.session_state.source_label}\n"
        f"Processed: {st.session_state.processed_at}\n"
        + "=" * 60
        + "\n\n"
    )
    transcript = to_text(results.get("transcript"))
    summary = to_text(results.get("summary")) or "No summary was generated."
    insights = "\n".join(
        [
            _section("Action items", numbered(to_items(results.get("action_items")))),
            _section("Key decisions", numbered(to_items(results.get("key_decisions")))),
            _section("Open questions", numbered(to_items(results.get("open_questions")))),
        ]
    )
    chat = "\n\n".join(
        f"{'You' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in st.session_state.chat_history
    )
    report = "\n".join(
        [
            header + _section("Summary", summary),
            insights,
            _section("Chat history", chat) if chat else "",
            _section("Transcript", transcript),
        ]
    )
    return {
        "transcript": header + _section("Transcript", transcript),
        "summary": header + _section("Summary", summary),
        "insights": header + insights,
        "chat": header + _section("Chat history", chat) if chat else "",
        "report": report,
    }


def render_export(results: dict) -> None:
    section_header("⬇️ Export", "Download your results as plain-text files.")
    exports = build_exports(results)
    slug = slugify(clean_title(results.get("title")))

    cards = [
        ("📝", "Transcript", "The complete transcript.", "transcript"),
        ("🧾", "Summary", "The AI-generated summary.", "summary"),
        ("✅", "Action items & decisions", "Action items, key decisions and open questions.", "insights"),
        ("📦", "Full report", "Summary, insights, chat history and transcript in one file.", "report"),
    ]
    if exports["chat"]:
        cards.append(("💬", "Chat history", "Your questions and the assistant's answers.", "chat"))

    for row_start in range(0, len(cards), 2):
        cols = st.columns(2)
        for col, (icon, title, text, key) in zip(cols, cards[row_start : row_start + 2]):
            with col, st.container(border=True):
                st.markdown(
                    f'<div class="gv-card-icon">{icon}</div><div class="gv-card-title">{title}</div>'
                    f'<div class="gv-card-text">{text}</div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                st.download_button(
                    f"Download {key}.txt",
                    data=exports[key].encode("utf-8"),
                    file_name=f"{slug}_{key}.txt",
                    mime="text/plain",
                    key=f"dl_{key}",
                    **DL_FULL,
                )


# ──────────────────────────────────────────────────────────────────────────────
# 13. Entry point
# ──────────────────────────────────────────────────────────────────────────────
def render_backend_error() -> None:
    st.error("The backend could not be imported, so the app cannot start.", icon="🚫")
    st.markdown(
        "- Activate the project's virtual environment before running `streamlit run app.py`.\n"
        "- Make sure everything in `requirements.txt` is installed in that environment.\n"
        "- Make sure the CLI part of `main.py` is inside `if __name__ == \"__main__\":`."
    )
    with st.expander("Technical details"):
        st.code(BACKEND_IMPORT_ERROR or "", language="text")


def main() -> None:
    init_session_state()
    inject_css()

    if BACKEND_IMPORT_ERROR:
        render_backend_error()
        st.stop()

    job = render_sidebar()
    if job:
        run_processing(job)  # reruns the app on success

    results = st.session_state.results
    if results is None:
        render_welcome()
        return

    page = st.session_state.get("page", PAGES[0])
    if page == PAGES[1]:
        render_chat(results)
    elif page == PAGES[2]:
        render_transcript(results)
    elif page == PAGES[3]:
        render_export(results)
    else:
        render_dashboard(results)


main()