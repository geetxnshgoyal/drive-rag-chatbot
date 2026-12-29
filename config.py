import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = "nomic-embed-text"  # fixed: saved vectors only match the model that made them
KEY_FILE = os.getenv("GOOGLE_KEY_FILE", "service-account.json")
FOLDER_ID = os.getenv("DRIVE_FOLDER_ID", "")
INDEX_FILE = os.getenv("INDEX_FILE", "data/index.npz")
TESSDATA = os.getenv("TESSDATA_PREFIX", "tessdata")  # language file for reading scanned PDFs
RESTRICTED_FOLDER = "restricted"  # never indexed, so its text can never be in an answer
ARCHIVE_FOLDER = "archive"  # old versions: searched only when the request asks for them
MAX_FILE_MB = 20
CHUNK_WORDS = 150
TOP_K = 5
MIN_SIM = 0.55  # below this, no chunk is close enough to the question
