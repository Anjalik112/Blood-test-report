from crewai import Task
from agents import doctor, verifier, nutritionist,exercise_agent, abnormal_agent
from tools.tools import BloodTestReportTool, BloodReportSummaryTool, AbnormalInfoSearchTool, NutritionAdviceTool, ExerciseAdviceTool
from typing import List, Optional
from celery_config import celery_app  # Import celery app instance
from time import sleep

# CHANGED:
# Original task definitions were comedic and fictional.
# Rewritten for real medical analysis and production use.

# NEW:
# Helper function to create tasks in a reusable way,
# avoiding repetition and making future changes simpler.
def create_task(
    *,
    description: str,
    expected_output: str,
    agent,
    tools: Optional[List] = None,
) -> Task:
    return Task(
        description=description.strip(),
        expected_output=expected_output.strip(),
        agent=agent,
        tools=tools or [],
        inputs={
            "query": "{query}",
            "report_text": "{report_text}",
            
        },
        async_execution=False,
    )


# CHANGED:
# Rewritten help_patients task:
# - Original task gave comedic and potentially unsafe advice.
# - Now provides real medical summary and analysis goals.
COMMON = """
Blood test results, parsed and flagged by code using the ranges printed on the report.
Treat every value and flag as correct; never change them or add tests that are not listed.

All results:
{findings_table}

Out of range or exactly on a limit:
{abnormal_list}
"""

help_patients = create_task(
    description=COMMON + """
The user asked: "{query}"

As the Doctor Agent, write for the person who owns this report:
1. Overall picture in one or two sentences.
2. What the out-of-range results mean together, and the most likely causes.
3. Two or three follow-up tests or questions worth raising at the next consultation.
Speak directly and confidently, like a doctor explaining a report. Under 170 words.
""",
    expected_output="A doctor-style interpretation: overall picture, likely causes, follow-up tests. Under 170 words.",
    agent=doctor,
)

question_task = create_task(
    description=COMMON + """
The user asked one specific question: "{query}"

As the Doctor Agent, answer only this question, directly, in 1 to 4 sentences.
Use the results above and quote the value, unit and reference range when they are relevant.
If the question cannot be answered from these results, say so in one sentence.
Do not add a general interpretation of the whole report.
""",
    expected_output="A direct answer to the user's question in 1 to 4 sentences.",
    agent=doctor,
)

abnormal_task = create_task(
    description=COMMON + """
As the Abnormal Findings Agent, write one bullet per out-of-range result:
- <Test> (<value> <unit>, <low/high/at limit>): <what the test measures and what such a value commonly relates to>
If nothing is out of range, say so in one sentence. Under 130 words. Do not add links.
""",
    expected_output="One bullet per out-of-range result. Under 130 words.",
    agent=abnormal_agent,
)

nutrition_analysis = create_task(
    description=COMMON + """
Curated food notes for each flagged result (from the project's nutrition knowledge base):
{nutrition_notes}

The user asked: "{query}"

As the Nutritionist Agent, answer the question if it is about food, and turn these notes into a simple plan:
- Breakfast, Lunch, Dinner, Snacks: one line each with specific foods drawn from the notes.
- Eat more of: 3 to 5 items.  Cut back on: 2 to 4 items.
- Protein: aim for about 1.2 g per kg of body weight per day.
Under 170 words.
""",
    expected_output="A meal-by-meal plan with eat-more and cut-back lists. Under 170 words.",
    agent=nutritionist,
)

exercise_routine = create_task(
    description=COMMON + """
Base daily routine (from the project's exercise knowledge base):
{exercise_base}

The user asked: "{query}"

As the Exercise Coach Agent, answer the question if it is about exercise, and adapt this routine to the flagged results:
- Keep the same sections (pranayama, yoga, cardio, strength, meditation, hydration and rest).
- For each section give the adjusted duration and intensity, and say briefly why when a flagged result changes it.
Under 170 words.
""",
    expected_output="The base routine adapted to the flagged results, section by section. Under 170 words.",
    agent=exercise_agent,
)

# cbc_trend_task = create_task(
#         description="""
#         You have the patient’s full blood report text:
        
#         {report_text}
#         Extract every CBC parameter (with its date) from each report—use the full PDF text, not just the summary—  
#         and then produce a visualization (line or bar chart) showing how key values  
#         (e.g. Hemoglobin, WBC count, Platelet count) change over those dates.
#     """,
#         expected_output="A single time-series chart (or set of charts) displaying trends of CBC parameters across the provided dates.",
#         agent=CBCVisualizer,
#     )

verification = create_task(
    description="""
        Assess whether the provided text appears to be a blood test report.

        Respond with:
        - Yes/No conclusion.
        - Any reasons for your determination.
    """,
    expected_output="Verification result indicating if the input is a blood test report.",
    agent=verifier,
)

@celery_app.task
def process_blood_report(file_path: str, query: str):
    # Simulating a long-running task.
    # Replace with actual call to your analysis pipeline as needed.
    sleep(5)
    print(f"Processing blood test report for file: {file_path} with query: {query}")
    return {"status": "success", "file": file_path, "query": query}