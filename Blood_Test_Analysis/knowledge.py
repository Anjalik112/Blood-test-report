"""Look up the curated knowledge in tools/tools.py for each flagged result.

The nutrition suggestions, exercise routine and reference links were written by hand
in the tools. Here they are applied in code, for every flagged result, so the agents
always get them instead of having to decide to call a tool.
"""
from __future__ import annotations

from tools.tools import AbnormalInfoSearchTool, ExerciseAdviceTool, NutritionAdviceTool

LOW_FOODS = NutritionAdviceTool.LOW_SUGGESTIONS
HIGH_FOODS = NutritionAdviceTool.HIGH_SUGGESTIONS
LINKS = AbnormalInfoSearchTool.model_fields["URL_MAP"].default if hasattr(AbnormalInfoSearchTool, "model_fields") else AbnormalInfoSearchTool.URL_MAP

# Report names that differ from the names used in the tools.
ALIASES = {
    "total rbc count": "RBC Count",
    "mean corpuscular volume (mcv)": "MCV",
    "total wbc count": "Total Leukocyte Count (TLC)",
    "red cell distribution width (rdw)": "RDW",
}


def _lookup(table: dict, name: str):
    """Exact name, then a known alias, then the name without its bracket part."""
    if name in table:
        return table[name]
    alias = ALIASES.get(name.lower())
    if alias and alias in table:
        return table[alias]
    base = name.split("(")[0].strip()
    for key, value in table.items():
        if key.replace("\\", "").split("(")[0].strip().lower() == base.lower():
            return value
    return None


def side(row: dict) -> str:
    """'low' or 'high' for out-of-range rows; rows exactly on a limit take that limit's side."""
    if row["status"] in ("low", "high"):
        return row["status"]
    low = row["range"].split("-")[0].strip()
    try:
        return "low" if float(low) == row["value"] else "high"
    except ValueError:
        return "high"


def flagged(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["status"] != "normal"]


def nutrition_notes(rows: list[dict]) -> str:
    lines = []
    for r in flagged(rows):
        s = side(r)
        tip = _lookup(LOW_FOODS if s == "low" else HIGH_FOODS, r["test"])
        if tip:
            lines.append(f"- {r['test']} ({s}): {tip}")
    return "\n".join(lines) if lines else "No result-specific food notes; give balanced-diet guidance."


def exercise_base() -> str:
    """The daily routine from ExerciseAdviceTool, without the optional web search."""
    import os
    key = os.environ.pop("SERPER_API_KEY", None)  # skip the web search; keep it fast and free
    try:
        text = ExerciseAdviceTool()._run()
    finally:
        if key is not None:
            os.environ["SERPER_API_KEY"] = key
    return "\n".join(l for l in text.splitlines() if "External resources" not in l).strip()


def reference_links(rows: list[dict]) -> str:
    lines = []
    for r in flagged(rows):
        url = _lookup(LINKS, r["test"])
        if url and url.startswith("http"):
            lines.append(f"- {r['test']}: {url}")
    return "\n".join(lines)
