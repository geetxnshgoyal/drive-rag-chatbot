"""The HTTP API: start a sync, see how it went, ask a question."""

import threading
from functools import lru_cache
from pathlib import Path

import httpx
import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from google.auth.exceptions import GoogleAuthError
from pydantic import BaseModel, Field

import config as C
import rag
import sync
from connectors import google_drive
from search.index import Index

app = FastAPI(title="Drive RAG Chatbot")
syncing = threading.Lock()
state = {"status": "not started"}
MODEL_DOWN = "Ollama is not answering. Run `ollama serve` and pull both models (README, step 1)."


class Question(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    folder: str | None = Field(None, description="Search only this Drive folder and its subfolders")
    file_name: str | None = Field(None, description="Search only this file")
    include_archive: bool = Field(False, description="Also search old versions in the Archive folder")
    model_config = {"json_schema_extra": {"examples": [{"query": "What is our refund policy?"}]}}


class Folder(BaseModel):
    folder: str = Field(max_length=500, description="Link or ID of a Drive folder. Leave out the body to keep the folder.")


class Citation(BaseModel):
    file_name: str
    folder: str
    page: int | None
    link: str | None


class Answer(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation]


@lru_cache(maxsize=1)
def _index():
    return Index()


@lru_cache(maxsize=256)  # the same question again is answered at once, until the next sync
def _answer(index, query, folder, file_name, include_archive):
    return rag.answer(index, query, folder, file_name, include_archive)


def _sync(drive, folder):
    global state
    try:
        report = sync.run(drive, folder)
        _index.cache_clear()
        _answer.cache_clear()
        state = {"status": "done", **report}
    except Exception as e:  # the old index is still there, so questions keep working
        state = {"status": "failed", "error": _why(e)}
        if state["error"] is None:
            state["error"] = "Unexpected error. The server log has the details."
            raise
    finally:
        syncing.release()


def _why(e):
    if isinstance(e, requests.HTTPError):
        return (f"Google Drive answered {e.response.status_code}. Check the folder's link, and that the folder is "
                f"shared with {_account() or 'the service account'}.")
    if isinstance(e, (requests.RequestException, GoogleAuthError)):
        return "Could not sign in to Google Drive. Check the internet and the key file."
    if isinstance(e, httpx.HTTPError):
        return MODEL_DOWN


def _account():
    """The robot user's email: a folder must be shared with it."""
    try:
        return google_drive.session().credentials.service_account_email
    except (OSError, ValueError, GoogleAuthError):
        return None


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/sync-drive", status_code=202)
def start_sync(tasks: BackgroundTasks, change: Folder | None = None):
    """Start a sync in the background, of the same folder or of a new one.

    Questions still work while it runs. See the result with GET /sync-drive.
    """
    global state
    now = _index().folder
    link = change.folder if change else now["id"] if now else C.FOLDER_ID
    if not link:
        raise HTTPException(400, "Choose a Drive folder first.")
    try:
        drive = google_drive.session()
    except FileNotFoundError:
        raise HTTPException(500, f"{C.KEY_FILE} is missing (README, step 2).")
    except (ValueError, GoogleAuthError):
        raise HTTPException(500, f"{C.KEY_FILE} is not a service account key (README, step 2).")
    try:
        folder = google_drive.find_folder(drive, link)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except (requests.RequestException, GoogleAuthError) as e:
        raise HTTPException(502, _why(e))
    if not syncing.acquire(blocking=False):
        raise HTTPException(409, "A sync is already running.")
    state = {"status": "running"}
    tasks.add_task(_sync, drive, folder)
    return state


@app.get("/sync-drive")
def sync_result():
    """The files that can be searched now, and how the last sync went: what changed, what was skipped, and why."""
    files = {r["doc_id"]: {k: r[k] for k in ("file_name", "folder", "link")} for r in _index().rows}
    return {**state, "folder": _index().folder, "account": _account(), "files": list(files.values())}


@app.post("/ask")
def ask(q: Question) -> Answer:
    """Answer a question from the Drive files, and name the files the answer came from."""
    index = _index()
    if not index.rows:
        raise HTTPException(409, "Nothing is indexed yet. Call POST /sync-drive first.")
    try:
        return _answer(index, q.query, q.folder, q.file_name, q.include_archive)
    except httpx.HTTPError:
        raise HTTPException(503, MODEL_DOWN)
