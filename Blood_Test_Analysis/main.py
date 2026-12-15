from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from datetime import date
from typing import Optional
import os
import uuid
from datetime import datetime
import logging
import time
import pdfplumber
from crew_runner import run_crew_pipeline  

from database import reports_collection  

app = FastAPI(title="Blood Test Report Analyser")

# Let the portfolio site call this API from the browser.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])

# Public demo guard: cap analyses per day and upload size so nobody burns the Groq quota.
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "30"))
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
_usage = {"day": date.today(), "count": 0}


def check_daily_limit():
    if _usage["day"] != date.today():
        _usage["day"], _usage["count"] = date.today(), 0
    if _usage["count"] >= DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Daily demo limit of {DAILY_LIMIT} analyses reached. Try again tomorrow.")
    _usage["count"] += 1


@app.get("/health")
def health():
    return {"status": "ok", "analyses_today": _usage["count"], "daily_limit": DAILY_LIMIT}


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def extract_user_name_from_pdf(file_path: str) -> str:
    """
    Simple function to extract 'Name' from the PDF text.
    This can be improved for more complex formats.
    """
    user_name = None

    try:
        with pdfplumber.open(file_path) as pdf:
            text = ''
            for page in pdf.pages:
                text += page.extract_text() or ''

        for line in text.splitlines():
            if 'Name' in line:
                parts = line.split(':', 1)
                if len(parts) == 2:
                    user_name = parts[1].strip()
                    break
    except Exception as e:
        logger.warning(f"Failed to extract name from PDF: {e}")

    return user_name or 'Unknown User'

@app.post("/analyze")
async def analyze_blood_report(
    file: UploadFile = File(...),
    query: str      = Form(...),
) -> JSONResponse:
    # 1) Save upload and extract name
    file_id = str(uuid.uuid4())
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, f'blood_test_report_{file_id}.pdf')

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF too large (max 2 MB).")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    check_daily_limit()
    with open(file_path, 'wb') as f:
        f.write(content)

    # The name is only read when reports are saved to a database (never on the public demo).
    user_name = extract_user_name_from_pdf(file_path) if reports_collection is not None else None

    # 2) Run pipeline (returns filtered sections)
    t0 = time.perf_counter()
    try:
        # CrewAI is blocking: run it in a worker thread so the server stays responsive.
        reports = await run_in_threadpool(run_crew_pipeline, query=query.strip(), file_path=file_path)
    except Exception as e:
        logger.exception("Error during report analysis.")
        raise HTTPException(status_code=502, detail=f"Pipeline error: {e}")
    finally:
        # Cleanup temp file
        try:
            os.remove(file_path)
        except Exception:
            pass

    # 3) Build document for MongoDB
    document = {
        'user_name':            user_name,
        'query':                query,
        **reports,  # includes doctor_report, abnormal_info, etc.
        'original_file_name':   file.filename,
        'timestamp':            datetime.utcnow(),
        'db_error':             None,
        'report_id':            None,
    }

    # 4) Save to MongoDB, only when MONGO_URI is set (the public demo stores nothing)
    if reports_collection is not None:
        try:
            result = await reports_collection.insert_one(document)
            document['report_id'] = str(result.inserted_id)
        except Exception as db_err:
            logger.exception("Error saving to MongoDB.")
            document['db_error'] = str(db_err)

    # 5) Construct response
    response = {
        'status':         'success',
        'query':          document['query'],
        **{k: document[k] for k in reports.keys()},
        'file_processed': document['original_file_name'],
        'report_id':      document['report_id'],
        'elapsed_ms':     round((time.perf_counter() - t0) * 1000),
    }

    return JSONResponse(content=response)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('main:app', host='0.0.0.0', port=int(os.getenv('PORT', 8000)))
