# Blood Report Analyzer: multi-agent AI on lab reports

**Live demo:** https://anjalik112.github.io/#lab-blood
**API:** https://askulkarniii-blood-report-api.hf.space/docs

Started in 2025 as a debugging assignment; rebuilt in Dec 2026 with code-based flagging, question routing and free-tier pacing.

Upload a lab report PDF and ask a question. Code reads every result and checks it against the reference range printed on the report. Then one or more CrewAI agents (Doctor, Abnormal findings, Nutritionist, Exercise coach) explain the results. Code checks each answer before it is shown.

## How it works

```
PDF ─► pdfplumber text (stays on the server)
    ─► report_parser.py   every result row + low / high / normal / at limit, from the report's own ranges
    ─► 0 rows?            stop: "couldn't read any results", nothing is sent to the LLM
    ─► safety.py          critical-value check, then build the LLM input from the parsed table only
    ─► agents (Groq)      only the agent(s) the question needs; all four for a full analysis
    ─► safety.py          remove sentences with wrong values, medicines, doses or diagnoses
    ─► response           answer + disclaimer + critical warning + parsed results + what the checks removed
```

- **The LLM never decides whether a value is high or low.** `report_parser.py` does that, using the range printed on the report.
- **No personal data goes to the LLM.** The agents get only the parsed table (test, value, unit, range, status), never the raw PDF text, so names, ages, IDs, phone numbers and addresses stay on the server. The upload is deleted after the request, and on the public demo nothing is stored. A unit test checks this.
- **Critical values are decided in code.** Haemoglobin, platelets, total WBC, glucose, potassium and sodium are checked against conservative critical limits, after unit conversion (for example 38,000 /cumm becomes 38 ×10³/µL). Code writes the warning, not the model.
- **Every answer is checked.** If a sentence names a test and quotes a number that is not that report's value or limit, it is removed. So is any sentence that names a medicine, a supplement product or a dose, or that states a diagnosis ("you have…"). The response lists what was removed and why.
- **A disclaimer is added by code** to every response.
- Each agent gets only its own curated knowledge (`knowledge.py`, built on `tools/tools.py`): food notes for each flagged result, a base exercise routine and reference links.
- **Groq free tier:** the agents run one at a time and are paced to stay under 8,000 tokens a minute, with one retry on a rate limit or an empty answer from the reasoning model.

## Evaluation

**Parser** (`evals/parser_eval.py`, full table in [evals/parser_results.md](Blood_Test_Analysis/evals/parser_results.md)). Every row was labelled by hand. The reports are 3 public sample/dummy reports (one has 6 pages) and 2 synthetic reports that cover the layouts the samples don't:

| | New parser | Old parser |
| --- | --- | --- |
| Result rows found (88 labelled) | **88 / 88** | 50 / 88 (57%) |
| Extra rows that aren't results | 0 | 0 |
| Status (low / high / normal / at limit) right | **88 / 88** | |
| Agrees with the lab's own H/L flag | 9 / 9 | |
| Critical values found on the critical report | 4 / 4, no false alarms on the other 4 reports | |

The parser was written while looking at these reports, so treat 88/88 as a regression check, not as accuracy on labs it has never seen. Layouts it skips are listed under Limitations.

**Tests:** `python -m pytest -q Blood_Test_Analysis/tests` covers `< 200`, `> 40`, `up to`, values on a limit, `1,50,000`, H/L flags, multi-page text, non-result lines, the personal-data check, critical values and the answer verifier. They also run on every push (GitHub Actions).

## Limitations

- These rows are skipped, so they are never flagged wrongly, but they are not analysed either: qualitative results ("NOT DETECTED", "NON REACTIVE"), results given as a range ("2-4 /HPF"), multi-date trend tables and scanned PDFs without a text layer.
- The answer checker uses rules: number matching, a medicine list and diagnosis phrases. It can miss a wrong statement that has no number in it, and it can occasionally remove a harmless sentence.
- Critical limits differ between labs and between adults and children. The ones here are conservative adult limits, so they only trigger on clearly dangerous values.
- This is a portfolio project, not a medical device. Please use the sample reports or a dummy report, not your own medical records.

## Run it locally

Python 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

Create `Blood_Test_Analysis/.env` with `GROQ_API_KEY=...`. `MONGO_URI` is optional and saves reports to MongoDB only when set. Then:

```bash
cd Blood_Test_Analysis
uvicorn main:app --reload        # http://127.0.0.1:8000/docs
```

Tests and the parser eval:

```bash
pip install -r requirements-dev.txt
python -m pytest -q Blood_Test_Analysis/tests
cd Blood_Test_Analysis && python evals/parser_eval.py
```

### API

`POST /analyze` (multipart: `file` = PDF, `query` = text). The response contains:

- `answer`, or the sections a full analysis produces (`doctor_report`, `abnormal_info`, `nutrition_plan`, `exercise_routine`)
- `disclaimer` and `critical_alert`
- `results` (the parsed table)
- `safety_checks` (rows parsed, critical tests, lab-flag disagreements, sentences removed)
- `status`: `ok`, or `no_results` when nothing could be parsed
- `elapsed_ms`

`celery_config.py` and the MongoDB saving are optional extras from the original assignment.
