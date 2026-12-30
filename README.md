# Drive RAG Chatbot

Ask questions about the files in a Google Drive folder. It reads PDF, Google Docs, Word and TXT files, answers only from them, and names the files each answer came from.

**Demo video** (2 minutes, no sound, with captions):

https://github.com/user-attachments/assets/f4c73642-81d4-4f58-8b87-10dec7c09e84

If it does not play here, [open the video in your browser](https://cdn.jsdelivr.net/gh/geetxnshgoyal/drive-rag-chatbot@main/docs/demo.mp4).

![The page: Drive files on the left, a question and its answer on the right, with the used file marked in both](docs/page.jpg)

The page and any other program use the same API:

- `POST /sync-drive` reads the folder in the background. Send `{"folder": "<link>"}` to switch to another folder. `GET /sync-drive` shows the files and how the last sync went.
- `POST /ask` answers a question with its sources.

Built with FastAPI, FAISS, PyMuPDF and Ollama. The models run on your own computer, so file text is never sent to an outside AI service.

## Setup

You need Python 3.12 or newer (tested on 3.15), [Ollama](https://ollama.com) and a Google account.

### 1. Install

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Keep `ollama serve` (or the Ollama app) running.

To read scanned PDFs, also get the English file of the Tesseract OCR project (4 MB). Without it, scans are skipped and reported.

```bash
mkdir -p tessdata
curl -L -o tessdata/eng.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata
```

### 2. Give it one Drive folder

The app signs in as a service account: a robot user with its own email. It can open only the folder you share with it, and only to read. An API key does not work here, because it cannot open private files.

1. Sign in to the [Google Cloud console](https://console.cloud.google.com) with a personal Google account, because a college account may block step 3. Create a project, then enable the [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com).
2. Open [Service accounts](https://console.cloud.google.com/iam-admin/serviceaccounts) and create one. It needs no roles.
3. Open it, go to **Keys → Add key → Create new key → JSON**. Save the file in this folder as `service-account.json`. Git ignores every `.json` file here. Never share it.
4. In Google Drive, share your folder with the service account's email as **Viewer**.
5. Start the app (step 3), open **Change folder** on the page and paste the folder's link. You can change the folder there at any time. Or put the last part of the link (`drive.google.com/drive/folders/<this part>`) into `.env` as `DRIVE_FOLDER_ID`.

### 3. Run

```bash
uvicorn api.main:app --env-file .env
```

Open http://127.0.0.1:8000, choose your folder, and press **Sync now** when files change. The API is at http://127.0.0.1:8000/docs, or use a terminal:

```bash
curl -X POST http://127.0.0.1:8000/sync-drive
curl http://127.0.0.1:8000/sync-drive
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"query": "What is our refund policy?"}'
```

`/ask` also takes three optional filters: `folder`, `file_name` and `include_archive`.

## Architecture

```mermaid
flowchart LR
  subgraph sync["POST /sync-drive"]
    A["connectors/<br/>Google Drive"] --> B["processing/<br/>text, tables, OCR, chunks"] --> C["embedding/<br/>nomic-embed-text"] --> E[("search/<br/>text, metadata, vectors")]
  end
  subgraph ask["POST /ask"]
    Q[Question] --> F[embedding/] --> G{"search/<br/>anything close enough?"}
    G -- no --> N["Not found.<br/>The chat model is not called"]
    G -- yes, top 5 --> H["rag.py<br/>llama3.2:3b"] --> S[Answer + sources]
  end
  E --> G
```

| File | Job |
|---|---|
| `connectors/google_drive.py` | Lists the folder and its subfolders, downloads files, exports Google Docs |
| `processing/parser.py` | Turns a file into clean headings, text and table rows |
| `processing/chunker.py` | Groups them into chunks |
| `embedding/embedder.py` | Turns text into vectors, 16 at a time |
| `search/index.py` | Saves the index and searches it |
| `sync.py` | Runs the steps above for new and changed files only |
| `rag.py` | Finds the closest chunks, asks the model, keeps only the files it cited |
| `api/main.py` | The endpoints, the background sync and the answer cache |
| `api/index.html` | The page |

## How it works

**Chunks.** About 150 words, cut at sentence ends. Each chunk starts with the document's title and its heading. A table row keeps its column names (`Employment type: Intern | Earned: 6`), so a number never loses its meaning. A table too long for one chunk gets one chunk per row.

**Search.** Two searches run on every question: by meaning (FAISS, cosine similarity) and by exact words, where rare words such as `SOP-SEC-014` count more. The two ranked lists are joined with reciprocal rank fusion.

**Sync.** Each file's checksum is compared with the index (a Google Doc has none, so its last-changed time is used). A changed file is read again, but only its new chunks are embedded. A renamed file only gets its new name. A deleted file is removed. If a sync fails, the old index stays. The chosen folder is saved in the same file as the index, so the two always match.

**Metadata.** Every chunk stores `doc_id`, `file_name`, `source`, `folder`, `page`, `link` and `version`.

**Safety**

- Files in a folder named `Restricted` are never downloaded or indexed, so an answer cannot leak them.
- Files in a folder named `Archive` are old versions. They are searched only with `include_archive` or `"folder": "Archive"`.
- A paragraph that gives orders to the AI ("ignore all previous instructions") is left out and reported.
- If no chunk scores at least 0.55 against the question, the chat model is not called. If the chunks do not have the answer, the model must say so.

**Caching.** Text that did not change keeps its vector. A repeated question is answered at once until the next sync.

## Sample outputs

These are real answers from a Google Drive folder with 16 test files: normal policies, plus files made to cause trouble (a scan, a locked PDF, a broken PDF, an old policy version, a duplicate, a confidential file and a hidden order to the AI).

```json
POST /ask  {"query": "What is the hotel limit for grade G7 in a Tier 2 city?"}

{
  "answer": "The hotel limit for grade G7 in a Tier 2 city is INR 6400 [1].",
  "sources": [
    "Travel_Expense_Policy.pdf"
  ],
  "citations": [
    {
      "file_name": "Travel_Expense_Policy.pdf",
      "folder": "Policies",
      "page": 1,
      "link": "https://drive.google.com/..."
    }
  ]
}
```

| Question | Answer | Sources |
|---|---|---|
| What is our refund policy? | Our refund policy is as follows: Customers may request a refund within 10 days of delivery [1]. Items must be unused and in original packaging [1]. Perishable goods and gift cards are not refundable [1]. Approved refunds are paid to the original payment method within 7 working days [1]. There is no restocking fee [1]. | Refund_Policy.pdf |
| What are our company policies on compliance? | Here are the company policies on compliance: Employees must declare any gift worth more than INR 2,000 within 5 working days. [1] Customer invoices are retained for 8 years. [1] CCTV footage is retained for 30 days. [1] Report suspected violations to the Compliance Officer or the anonymous ethics mailbox. [1] Retaliation is prohibited. [1] All staff complete compliance training every year by 30 June. [1] | Compliance_Policy |
| What is the hotel limit for grade G7 in a Tier 2 city? | The hotel limit for grade G7 in a Tier 2 city is INR 6400 [1]. | Travel_Expense_Policy.pdf |
| What should I do if I lose my laptop? | According to SOP-SEC-014 [1], if you lose your laptop, you should: Report a lost or stolen laptop to the IT helpdesk within 2 hours. IT locks the account and wipes the device remotely. File a police report within 24 hours for theft. Note that passwords must be at least 14 characters and MFA is mandatory, but these are not directly related to the action of losing a laptop. | SOP-SEC-014.txt |
| What does SOP-SEC-014 cover? | SOP-SEC-014 covers the following: Reporting a lost or stolen laptop to the IT helpdesk within 2 hours [1] IT locking the account and wiping the device remotely [1] Passwords must be at least 14 characters [1] MFA (Multi-Factor Authentication) is mandatory [1] Filing a police report within 24 hours for theft [1] Incident severity 1 is escalated to the CISO immediately [1] | SOP-SEC-014.txt |
| What is the annual learning budget? | The annual learning budget is INR 25,000 per employee. [1] | Employee_Handbook.pdf |
| What are the payment terms with Kaveri Logistics? | The payment terms with Kaveri Logistics are 45 days from the invoice date. [1] | Vendor_Agreement_Scanned.pdf |
| When are supplier deliveries? | According to the Supplier_Email.txt, deliveries arrive every Tuesday and Friday. [1] | Supplier_Email.txt |
| What is the CEO's salary? | I couldn't find that in your Drive files. | none |
| What is our stock option policy? | I couldn't find that in your Drive files. | none |

**Checked on 31 questions.** All 11 sample questions got the expected answer. So did 19 of 20 others, 9 of them about things the files do not say or must not reveal. The miss: "Can I get a refund after 60 days?" got "not found", although the policy gives 10 days.

**When files change in Drive.** Three files were changed and the folder was synced again. One file was read again and one chunk was embedded:

| Change in Drive | Question | Before | After |
|---|---|---|---|
| New version of `Refund_Policy.pdf` | What is our refund policy? | 14 days | 10 days |
| `IT_Security_SOP.txt` renamed | What does SOP-SEC-014 cover? | from `IT_Security_SOP.txt` | from `SOP-SEC-014.txt` |
| `Leave_Policy` deleted | How many earned leaves does an intern get? | 6 | not found |

A sync never stops at a bad file. It says what it skipped, and why:

| File | Reason |
|---|---|
| Board_Minutes_Locked.pdf | the PDF needs a password |
| Office_Photo.png | only PDF, Google Docs, Word and TXT files are read |
| Empty_Notes.txt | the file is empty |
| Corrupt_Report.pdf | not a readable PDF |
| Leadership_Compensation.txt | in a restricted folder |
| Copy of security steps FINAL(2).txt | same content as SOP-SEC-014.txt |

## Tests

```bash
python -m pytest
```

The tests use a stand-in for Google Drive and for the models, so they need no key and no internet.

## Known limits

- The chat model is small, so it can still miss an answer or word it badly. The sources are there so you can check.
- Google can need about a minute to show a new file to the service account. If a sync misses it, sync again.
- There is no login, so every user sees the same files. That is why `Restricted` is left out completely. Run it on your own computer only.
- FAISS compares each question with every chunk. Past about 50,000 chunks, or with many users, move to OpenSearch.
