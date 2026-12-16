"""Runs the four specialist agents on a parsed, flagged blood report.

Pipeline:
  1. report_parser.py   - parse every result and flag it against the report's own ranges (code, not LLM)
  2. knowledge.py       - look up the curated food notes, exercise routine and reference links (code)
  3. agents, one by one - Doctor, Abnormal Findings, Nutritionist, Exercise Coach (LLM via Groq)
  4. safety.py          - every answer is checked in code before it is returned (values must
                          match the report; no medicines, doses or diagnoses), the critical-value
                          warning and the disclaimer are added by code

The agents only ever see the parsed results table (safety.build_llm_inputs), never the raw
PDF text, so names, IDs and phone numbers on the report are not sent to the LLM. If no
results can be parsed, no agent runs at all.

Groq's free tier allows about 8,000 tokens per minute, so the agents run one at a time
and the runner waits between them when the last minute's usage is close to the limit.
"""
import logging
import re
import time
from collections import deque

import pdfplumber
from crewai import Crew

from agents import abnormal_agent, doctor, exercise_agent, nutritionist
from knowledge import exercise_base, nutrition_notes, reference_links
from report_parser import abnormal_list, findings_table, flag_disagreements, parse_results
from safety import (DISCLAIMER, NO_RESULTS_MESSAGE, build_llm_inputs, critical_alerts,
                    critical_message, verify_output)
from task import abnormal_task, exercise_routine, help_patients, nutrition_analysis, question_task

logger = logging.getLogger(__name__)

# Which agent + task produces each section of the response, in running order.
SECTIONS = {
    "answer":           (doctor, question_task),
    "doctor_report":    (doctor, help_patients),
    "abnormal_info":    (abnormal_agent, abnormal_task),
    "nutrition_plan":   (nutritionist, nutrition_analysis),
    "exercise_routine": (exercise_agent, exercise_routine),
}

TPM_LIMIT = 8000          # Groq free tier, tokens per minute
TPM_SAFETY = 7000         # stay below the limit
EST_TOKENS_PER_AGENT = 2200
_usage: deque = deque()   # (timestamp, tokens) for the last minute, shared across requests


FULL_REPORT = ["doctor_report", "abnormal_info", "nutrition_plan", "exercise_routine"]


def sections_for_query(query: str) -> list[str]:
    """Pick which agents to run.

    - empty or "full analysis"        -> all four specialist agents
    - about food / about exercise     -> the nutritionist and/or the exercise coach
    - "what is out of range"          -> the abnormal findings agent
    - any other specific question     -> the doctor agent answers just that question
    """
    q = query.lower().strip()
    if not q:
        return FULL_REPORT
    wants_food = any(k in q for k in ("nutrition", "meal", "diet", "food", " eat"))
    wants_exercise = any(k in q for k in ("exercise", "workout", "yoga", "physical activity", "gym"))
    wants_full = any(k in q for k in ("full analysis", "full report", "complete", "everything", "all four", "summary", "summarise", "summarize", "overview"))
    wants_abnormal = any(k in q for k in ("out of range", "out-of-range", "abnormal", "which results", "what is wrong"))
    if wants_full or (wants_food and wants_exercise):
        return FULL_REPORT
    if wants_food:
        return ["nutrition_plan"]
    if wants_exercise:
        return ["exercise_routine"]
    if wants_abnormal:
        return ["abnormal_info"]
    return ["answer"]


def _tokens_last_minute() -> int:
    now = time.time()
    while _usage and now - _usage[0][0] > 60:
        _usage.popleft()
    return sum(t for _, t in _usage)


def _wait_for_budget(needed: int) -> None:
    """Sleep until the last minute's usage leaves room for `needed` tokens."""
    while _usage and _tokens_last_minute() + needed > TPM_SAFETY:
        wait = 61 - (time.time() - _usage[0][0])
        logger.info("Pacing for Groq's token limit: waiting %.0f s", max(wait, 1))
        time.sleep(max(wait, 1))


def _retry_wait_seconds(error: Exception) -> float | None:
    """If Groq says we hit the rate limit, return how long to wait before retrying."""
    text = str(error)
    if "rate_limit" not in text.lower() and "ratelimit" not in text.lower():
        return None
    m = re.search(r"try again in ([0-9.]+)s", text)
    wait = float(m.group(1)) if m else 20.0
    return min(max(wait + 2, 5.0), 40.0)


def _run_one(key: str, inputs: dict) -> str:
    agent, task = SECTIONS[key]
    for attempt in (1, 2):
        _wait_for_budget(EST_TOKENS_PER_AGENT)
        try:
            result = Crew(agents=[agent], tasks=[task], process="sequential").kickoff(inputs)
            used = getattr(getattr(result, "token_usage", None), "total_tokens", 0) or EST_TOKENS_PER_AGENT
            _usage.append((time.time(), used))
            return (result.raw or "").strip() or f"No {key.replace('_', ' ')} generated."
        except Exception as e:
            if "no content" in str(e).lower() and attempt == 1:
                # reasoning models occasionally return an empty answer; one retry usually fixes it
                logger.warning("Empty answer from the model on %s; retrying once", key)
                _usage.append((time.time(), EST_TOKENS_PER_AGENT))
                continue
            wait = _retry_wait_seconds(e)
            if wait is not None:
                _usage.append((time.time(), EST_TOKENS_PER_AGENT))
                if attempt == 1:
                    logger.warning("Groq rate limit hit on %s; retrying in %.0f s", key, wait)
                    time.sleep(wait)
                    continue
                return ("The free AI quota is busy right now (Groq allows about 8,000 tokens per minute). "
                        "Please try again in a minute.")
            logger.exception("Error running %s.", key)
            return f"Error during analysis: {e}"
    return f"No {key.replace('_', ' ')} generated."


def read_pdf_text(file_path: str) -> str:
    """All pages of the PDF as text (stays on the server; only parsed results go to the LLM)."""
    try:
        with pdfplumber.open(file_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        logger.exception("Could not read the PDF.")
        return ""


def run_crew_pipeline(query: str, file_path: str) -> dict:
    """Parse and flag the report in code, run the agents this query needs, check their answers."""
    rows = parse_results(read_pdf_text(file_path))
    alerts = critical_alerts(rows)
    result = {
        "disclaimer": DISCLAIMER,
        "critical_alert": critical_message(alerts),
        "results": [{k: r[k] for k in ("test", "value", "unit", "range", "status", "lab_flag")} for r in rows],
        "safety_checks": {"rows_parsed": len(rows), "critical": [a["test"] for a in alerts],
                          "lab_flag_disagreements": [r["test"] for r in flag_disagreements(rows)],
                          "removed_sentences": []},
    }

    if not rows:  # fail safe: nothing we can check, so don't ask the LLM to guess
        result["status"] = "no_results"
        result["answer"] = NO_RESULTS_MESSAGE
        return result

    inputs = build_llm_inputs(
        query=query,
        table=findings_table(rows),
        abnormal=abnormal_list(rows),
        nutrition=nutrition_notes(rows),
        exercise=exercise_base(),
    )

    for key in sections_for_query(query):
        text, removed = verify_output(_run_one(key, inputs), rows, query)
        for r in removed:
            r["section"] = key
        result["safety_checks"]["removed_sentences"] += removed
        result[key] = text

    # Reference links come from the curated link list in tools.py, added in code.
    links = reference_links(rows)
    if links and "abnormal_info" in result:
        result["abnormal_info"] += "\n\nRead more:\n" + links

    result["status"] = "ok"
    return result
