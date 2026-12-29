"""Read-only Google Drive access. The service account can open only the folders shared with it."""

import re

from google.auth.transport.requests import AuthorizedSession
from google.oauth2.service_account import Credentials
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

import config as C

API = "https://www.googleapis.com/drive/v3/files"
FOLDER = "application/vnd.google-apps.folder"
GDOC = "application/vnd.google-apps.document"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def session():
    scopes = ["https://www.googleapis.com/auth/drive.readonly"]
    s = AuthorizedSession(Credentials.from_service_account_file(C.KEY_FILE, scopes=scopes))
    busy = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=busy))
    return s


def find_folder(s, link):
    """{"id", "name"} of the folder behind a Drive link or ID. ValueError if it is not a folder."""
    found = re.search(r"(?:/folders/|[?&]id=)([\w-]+)", link) or re.fullmatch(r"\s*([\w-]+)\s*", link)
    if not found:
        raise ValueError("That is not a link to a Drive folder.")
    r = s.get(f"{API}/{found[1]}", params={"fields": "name, mimeType"}, timeout=30)
    r.raise_for_status()
    if r.json()["mimeType"] != FOLDER:
        raise ValueError("That link is a file, not a folder.")
    return {"id": found[1], "name": r.json()["name"]}


def list_files(s, folder_id, path=""):
    """Every file in the folder and its subfolders, with its folder path, such as "HR/Forms"."""
    params = {
        "q": f"'{folder_id}' in parents and trashed = false",
        "fields": "nextPageToken, files(id, name, mimeType, modifiedTime, md5Checksum, size, webViewLink)",
        "pageSize": 100,
    }
    while True:
        r = s.get(API, params=params, timeout=30)
        r.raise_for_status()
        body = r.json()
        for f in body["files"]:
            if f["mimeType"] == FOLDER:
                yield from list_files(s, f["id"], f"{path}/{f['name']}".strip("/"))
            else:
                yield {**f, "folder": path}
        if "nextPageToken" not in body:
            return
        params["pageToken"] = body["nextPageToken"]


def download(s, f):
    """The file's bytes. A Google Doc has none of its own, so Drive exports it as Word, which keeps its tables."""
    if f["mimeType"] == GDOC:
        r = s.get(f"{API}/{f['id']}/export", params={"mimeType": DOCX}, timeout=60)
    else:
        r = s.get(f"{API}/{f['id']}", params={"alt": "media"}, timeout=60)
    r.raise_for_status()
    return r.content
