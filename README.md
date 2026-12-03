# Blood Report Analyzer: multi-agent AI on lab reports

**Live demo:** https://anjalik112.github.io/#lab-blood
**API:** https://askulkarniii-blood-report-api.hf.space/docs

- Results are parsed and flagged **in code** (`report_parser.py`) against the reference ranges printed on each report. The LLM never decides whether a value is high or low.
- Four CrewAI agents: **Doctor**, **Abnormal findings**, **Nutritionist** and **Exercise coach**. Each gets only its own curated knowledge (`knowledge.py`, built on `tools/tools.py`).
- A question goes to just the agent it needs; an empty question runs all four.
- Runs on Groq's free tier: agents are paced to stay under 8,000 tokens/minute, with a retry on rate limits and on empty answers from the reasoning model.
# âœ… Project Setup and Execution Guide
## ðŸ”§ Project Installation

**1. Download & Extract Project**  
- Download the ZIP file from the provided link.  
- Extract into any folder.
**2. Python Version**  
Use **Python 3.10.x** (not 3.13): Some libraries in requirements.txt do not support Python 3.13.
This project has been tested and works with Python 3.10.x.
```bash
brew install python@3.10
```
**3. Create Virtual Environment**

```bash
python3.10 -m venv venv
source venv/bin/activate
```
**4. Install Dependencies**

```bash
pip install -r requirement.txt
```
**5. Create `.env` File**
```env
SERPER_API_KEY="your_serper_api_key_here"
GROQ_API_KEY="your_groq_api_key_here"
MONGO_URI="mongodb+srv://<username>:<password>@cluster0.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
CELERY_BROKER_URL="redis://localhost:6379/0"
CELERY_RESULT_BACKEND="redis://localhost:6379/0"
```
---
## âœ… Summary of Bugs Fixed and Improvements

### âœ… **main.py**

| Issue                           | Solution                                             |
|---------------------------------|------------------------------------------------------|
| Blocking sync code in FastAPI   | Replaced with `run_crew_pipeline` for async safety   |
| No logging                      | Added Python logging                                 |
| Missing user name extraction    | Added PDF extraction for patient name               |
| No DB storage                    | Integrated MongoDB                                  |
| Poor error handling             | Added specific try/excepts and logs                  |
| Temp file cleanup issues        | Improved with safe deletion + logs                   |
---
### âœ… **agents.py**

| Issue                               | Solution                                              |
|-------------------------------------|-------------------------------------------------------|
| Comedy/fake agents                  | Created serious medical agents                        |
| Wrong attribute `tool=[]`           | Fixed to `tools=[]`                                   |
| Excessive token use with multiple agents | Disabled nutrition/exercise agents temporarily |
| No docs/comments                    | Added documentation                                   |

âœ… **Active Agents:**

- Senior Doctor â†’ Analyzes blood reports
- Verifier â†’ Validates report type
---
### âœ… **task.py**

| Issue                        | Solution                                            |
|------------------------------|-----------------------------------------------------|
| Comedic/fake task logic      | Rewrote for real medical summaries                  |
| Unsafe recommendations       | Removed comedic or dangerous advice                |
| All tasks on Doctor agent    | Split tasks among specialized agents               |
| Repetitive task code         | Introduced `create_task` helper function            |

âœ… New Features:

- Medical summaries
- Abnormal findings detection
- Celery support for background processing
---
### âœ… **tools.py**

| Issue                            | Solution                                                |
|----------------------------------|---------------------------------------------------------|
| Mixed sync/async tools           | Standardized with `BaseTool` pattern                    |
| Missing PDF loader               | Replaced with `PDFPlumberLoader`                        |
| Missing EnvVar patch             | Added CrewAI patch                                      |
| Dummy logic                      | Added placeholders + TODO comments                      |
| Double newlines in text          | Added text cleaning                                     |
| Token overflow from large PDFs   | Truncate to safe character limit (~3000)                |

âœ… New Tools:

- **BloodTestReportTool** â†’ Extracts text from PDFs
- **SerperDevTool** â†’ Placeholder for web search
- **NutritionTool/ExerciseTool** â†’ Structured but disabled until future work
---
### âœ… **crew_pipeline.py** (New File)

| Purpose                           | Details                                               |
|-----------------------------------|-------------------------------------------------------|
| Centralizes CrewAI orchestration  | Clean, reusable function for running CrewAI           |
| Handles PDF reading, tasks, agent calls | Keeps FastAPI routes clean                    |
| Improves error handling           | Logs all pipeline exceptions                          |
---
### âœ… **celery_config.py** (New File)---Bonus task

| Purpose                       | Details                                             |
|-------------------------------|-----------------------------------------------------|
| Handles background processing | Keeps FastAPI non-blocking                          |
| Redis as broker and result backend | Default config                                 |
| Easily extendable for heavy workloads | Add workers as needed                      |
---

### âœ… MongoDB Integration---Bonus Task
âœ… **Saves:**

- user_name
- query
- analysis
- original_file_name
- timestamp
âœ… **Benefits:**
- Auditing & traceability
- Search previous reports
- Ready for dashboards
---

## âœ… How to Run the Project

### Start FastAPI

```bash
uvicorn main:app --reload
```

Visit API docs:

```
http://127.0.0.1:8000/docs
```

---

### Start Celery Worker

In a new terminal:

```bash
celery -A Blood_Test_Analysis.celery_config.celery_app worker --loglevel=info
```
---
## âœ… How to Use the API

### Option 1 â€“ cURL
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "file=@path/to/your/blood_test_report.pdf" \
  -F "query="YOUR_QUERY"
```
âœ… Example Response:

```json
{
  "status": "success",
  "user_name": "NAME",
  "query": "YOUR_QUERY",
  "analysis": "...",
  "file_processed": "...",
  "report_id": "..."
}
```
---
### Option 2 â€“ Streamlit Frontend
Run:
```bash
streamlit run path/to/your/streamlit_script.py
```
Then visit:
```
http://localhost:8501
```
âœ… Upload PDF â†’ Enter Query â†’ See Results
## âœ… Benefits of Each Approach

| Method       | Best For                           |
|--------------|-------------------------------------|
| **cURL**     | Quick testing & automation         |
| **Streamlit**| Easy UI for non-developers         |

âœ… **Thatâ€™s it!** System is ready for reliable, professional blood test analysis.

## âœ… Sample Outputs

### MongoDB Output

![MongoDB Output](Blood_Test_Analysis/output/img/MongoDB.png)
---
### Streamlit Output

![Streamlit Output](Blood_Test_Analysis/output/img/Streamlit_output.png)


