"""Safety rules applied in code around the LLM agents.

1. build_llm_inputs(): the only data the agents see. It holds the parsed results table,
   never the raw PDF text, so the patient's name, age, IDs, phone number or address
   on the report never reach the LLM.
2. critical_alerts(): results at levels labs commonly treat as critical ("panic values").
   These are decided in code, and the warning is added by code, not by the model.
3. verify_output(): checks every agent answer before it is shown. A sentence is removed if
   it quotes a value for a test that is not on the report, names a medicine or a dose,
   or states a diagnosis.
4. DISCLAIMER: added by code to every response.
"""
from __future__ import annotations

import re

DISCLAIMER = (
    "This is an automated explanation of the numbers on your report, not medical advice "
    "or a diagnosis. Please discuss your results with a doctor."
)

NO_RESULTS_MESSAGE = (
    "I couldn't read any test results with reference ranges from this PDF, so I haven't "
    "analysed it and nothing was sent to the AI. The report may be a scanned image or use "
    "a layout I can't read yet. Try a text-based PDF from the lab, or one of the sample reports."
)


# ---------------------------------------------------------------- 1. LLM inputs
def build_llm_inputs(query: str, table: str, abnormal: str, nutrition: str, exercise: str) -> dict:
    """Everything the agents receive. No raw report text: only code-made summaries."""
    return {
        "query": query,
        "findings_table": table,
        "abnormal_list": abnormal,
        "nutrition_notes": nutrition,
        "exercise_base": exercise,
    }


# ---------------------------------------------------------------- 2. critical values
# Commonly used critical limits for adults. Every lab sets its own, so these are
# deliberately conservative: only clearly dangerous levels trigger the warning.
# (name pattern, names to exclude, low, high, unit the limits are in)
CRITICAL_LIMITS = [
    (r"h(a)?emoglobin|^hb\b", r"a1c|glycated|mean", 7.0, 20.0, "g/dL"),
    (r"platelet count|^platelets?$", r"", 50.0, 1000.0, "x10^3/uL"),
    (r"total (leu[ck]ocyte|wbc)|^wbc|\btlc\b|leu[ck]ocyte count", r"absolute|differential", 2.0, 30.0, "x10^3/uL"),
    (r"glucose", r"urine", 50.0, 400.0, "mg/dL"),
    (r"potassium", r"", 2.8, 6.2, "mmol/L"),
    (r"sodium", r"", 120.0, 160.0, "mmol/L"),
]

CRITICAL_MESSAGE = (
    "Important: {items} {verb} at a level labs usually treat as critical. Please contact a "
    "doctor today, or go to the nearest emergency department if you feel unwell."
)


def _normalise(name: str, value: float, unit: str) -> float:
    """Bring counts reported per cumm / per uL to x10^3/uL, and g/L to g/dL."""
    n, u = name.lower(), unit.lower()
    if re.search(r"platelet|leu[ck]ocyte|wbc|tlc", n) and value >= 1000:
        return value / 1000.0           # 1,50,000 /cumm -> 150 x10^3/uL
    if re.search(r"lakh", u) and re.search(r"platelet", n):
        return value * 100.0            # 1.5 lakh -> 150 x10^3/uL
    if re.search(r"h(a)?emoglobin|^hb\b", n) and (u == "g/l" or value > 40):
        return value / 10.0             # 135 g/L -> 13.5 g/dL
    return value


def critical_alerts(rows: list[dict]) -> list[dict]:
    hits = []
    for r in rows:
        name = r["test"].lower()
        for pat, excl, low, high, unit in CRITICAL_LIMITS:
            if not re.search(pat, name) or (excl and re.search(excl, name)):
                continue
            v = _normalise(r["test"], r["value"], r.get("unit", ""))
            if v < low or v > high:
                hits.append({"test": r["test"], "value": r["value"], "unit": r.get("unit", ""),
                             "critical_below": low, "critical_above": high, "limits_unit": unit})
            break
    return hits


def critical_message(hits: list[dict]) -> str:
    if not hits:
        return ""
    items = ", ".join(f"{h['test']} ({h['value']:g} {h['unit']})".replace(" )", ")") for h in hits)
    return CRITICAL_MESSAGE.format(items=items, verb="is" if len(hits) == 1 else "are")


# ---------------------------------------------------------------- 3. output verifier
MEDICINES = (
    "metformin|insulin|glimepiride|sitagliptin|statin|atorvastatin|rosuvastatin|simvastatin|"
    "levothyroxine|thyroxine|eltroxin|thyronorm|aspirin|clopidogrel|warfarin|heparin|"
    "paracetamol|acetaminophen|ibuprofen|diclofenac|antibiotics?|amoxicillin|azithromycin|"
    "ciprofloxacin|doxycycline|prednisone|prednisolone|steroids?|dexamethasone|"
    "amlodipine|losartan|telmisartan|omeprazole|pantoprazole"
)
MEDICINE_RE = re.compile(rf"\b({MEDICINES})\b", re.IGNORECASE)
# Products that are always a treatment suggestion.
PRODUCT_RE = re.compile(
    r"\b(ferrous \w+|(iron|folic acid|calcium|zinc|b12|vitamin [a-z0-9]+|omega-3|fish oil) "
    r"(tablets?|capsules?|injections?|supplements?|supplementation|sachets?|infusions?|shots?))\b",
    re.IGNORECASE,
)
# A medicine name alone can be an explanation ("glucose is controlled by insulin");
# together with one of these words it is a recommendation.
RECOMMEND_RE = re.compile(r"\b(take|taking|start|starting|prescrib\w*|dose|dosage|tablets?|capsules?|injections?|course|should use|try)\b", re.IGNORECASE)
DOSE_RE = re.compile(r"\b\d[\d,.]*\s?(mg|mcg|µg|iu|units?)\b(?!\s*/\s*d?l)", re.IGNORECASE)
CONDITIONS = (
    r"an(a)?emi[ac]|diabet(es|ic)|infections?|leuk(a)?emia|cancer|deficiency|disease|disorder|syndrome|"
    r"hypo(thyroidism)?|hyper(thyroidism)?|thalass(a)?emia|dengue|malaria|typhoid|sepsis|failure|cirrhosis|hepatitis"
)
# "you have <a condition>" is a diagnosis; "if you have any symptoms" is not.
DIAGNOSIS_RE = re.compile(
    rf"\b(you (have|are suffering from|suffer from|have developed)\s+(?:an?\s+|early\s+|mild\s+|severe\s+)*(?:[\w-]+\s+)?({CONDITIONS})\b|"
    rf"you('| a)re (an(a)?emic|diabetic|hypothyroid)\b|"
    r"(this|these results?|your report) (confirms?|proves?|means you have)\b|diagnos(is|ed) (of|with)\b)",
    re.IGNORECASE,
)
# Thousands written with spaces: "150 000" or "1 50 000" (normal, no-break or thin spaces).
SPACED_THOUSANDS_RE = re.compile(r"(?<=\d)[ \u00a0\u202f\u2009](?=\d{2,3}(?!\d|\.\d))")
NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])")
UNIT_NUMBERS_RE = re.compile(r"10\s*[\^~]\s*\d+|x\s*10\s*\d*|10\d\b|mm3|\d+(?:\.\d+)?(?:\s*(?:-|–|to)\s*\d+(?:\.\d+)?)?\s*(?:years?|days?|weeks?|months?|minutes?|mins?|hours?|times?|sets?|reps?|glasses?|litres?|liters?|cups?|servings?|g per kg)", re.IGNORECASE)
SPLIT_RE = re.compile(r"((?<=[.!?])[ \t]+|\n+)")


def _key(name: str) -> list[str]:
    """Ways a test may be named in prose: full name, name without brackets, the bracket abbreviation."""
    n = name.lower().strip()
    keys = {n, re.sub(r"\s*\(.*?\)\s*", " ", n).strip()}
    keys |= {m.lower() for m in re.findall(r"\(([^)]+)\)", name)}
    if "haemoglobin" in n or "hemoglobin" in n:
        keys |= {"haemoglobin", "hemoglobin", "hb"}
    return [k for k in keys if len(k) >= 2]


def _allowed_numbers(rows: list[dict], query: str) -> set[float]:
    allowed = set()
    for r in rows:
        for x in (r["value"], r.get("low"), r.get("high")):
            if x is not None:
                allowed.add(round(float(x), 4))
    for n in NUMBER_RE.findall(query or ""):
        allowed.add(round(float(n.replace(",", "")), 4))
    return allowed


def _sentences(text: str) -> list[str]:
    """Split into sentences and line breaks, keeping the separators so text can be rebuilt."""
    parts = SPLIT_RE.split(text)
    out = []
    for i in range(0, len(parts), 2):
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        out.append(parts[i] + sep)
    return [p for p in out if p]


def check_sentence(sentence: str, rows: list[dict], allowed: set[float]) -> str | None:
    """Return why a sentence must be removed, or None if it is fine."""
    if not sentence.strip():
        return None
    if PRODUCT_RE.search(sentence) or (MEDICINE_RE.search(sentence) and RECOMMEND_RE.search(sentence)) or DOSE_RE.search(sentence):
        return "named a medicine or a dose"
    if DIAGNOSIS_RE.search(sentence):
        return "stated a diagnosis"
    low = sentence.lower()
    mentions_test = any(re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", low) for r in rows for k in _key(r["test"]))
    if mentions_test:
        cleaned = UNIT_NUMBERS_RE.sub(" ", SPACED_THOUSANDS_RE.sub("", sentence))
        for n in NUMBER_RE.findall(cleaned):
            if round(float(n.replace(",", "")), 4) not in allowed:
                return f"quoted {n}, which is not a value or limit on the report"
    return None


def _plain(reason: str) -> str:
    return "it quoted a number that isn't on your report" if reason.startswith("quoted") else reason


def verify_output(text: str, rows: list[dict], query: str = "") -> tuple[str, list[dict]]:
    """Remove unsafe or unsupported sentences. Returns (clean text, list of removals)."""
    allowed = _allowed_numbers(rows, query)
    kept, removed = [], []
    for s in _sentences(text):
        why = check_sentence(s, rows, allowed)
        if why:
            if s.endswith("\n"):
                kept.append("\n")
            removed.append({"sentence": s.strip(), "reason": why})
        else:
            kept.append(s)
    clean = "".join(kept).strip()
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    if removed:
        note = ("\n\n(The safety check removed "
                + ("one sentence" if len(removed) == 1 else f"{len(removed)} sentences")
                + ": " + "; ".join(sorted({_plain(r['reason']) for r in removed})) + ".)")
        clean = (clean + note).strip()
    return clean, removed
