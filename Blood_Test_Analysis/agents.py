import os
from dotenv import load_dotenv
load_dotenv()
from tools.tools import BloodTestReportTool, BloodReportSummaryTool, AbnormalInfoSearchTool, NutritionAdviceTool, ExerciseAdviceTool
import time
from crewai import LLM
from crewai import Agent

# Load Groq API key from environment variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "groq/openai/gpt-oss-20b")

# CrewAI's own LLM wrapper (LiteLLM under the hood). gemma2-9b-it was retired by Groq.
# gpt-oss is a reasoning model: its hidden "thinking" counts against max_tokens.
# A low reasoning effort plus a 1,500-token cap leaves room for the actual answer
# (with a 600 cap it sometimes spent everything thinking and returned nothing).
llm = LLM(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0.3,
          max_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "1500")),
          reasoning_effort=os.getenv("REASONING_EFFORT", "low"))

# Four specialist agents. None of them decides whether a value is high or low:
# report_parser.py does that from the ranges printed on the report, and knowledge.py
# supplies the curated food, exercise and reference data from tools/tools.py.
doctor = Agent(
    role="Doctor Agent",
    goal="Interpret the flagged blood test results the way a doctor explains a report to a patient, and answer: {query}",
    backstory=(
        "You are the doctor in a team of AI agents that review blood test reports. You read the flagged "
        "results, explain what they can mean together and the common reasons for them, and say which "
        "follow-up tests or questions are worth raising at the next consultation. You never change a value "
        "or a flag, you do not diagnose, and you do not name medicines, supplements or doses."
    ),
    tools=[], llm=llm, verbose=True, memory=False, max_iter=2, max_rpm=14, allow_delegation=False,
)

abnormal_agent = Agent(
    role="Abnormal Findings Agent",
    goal="Explain every out-of-range result one by one in simple words.",
    backstory=(
        "You specialise in individual lab values. For each flagged test you explain what it measures and "
        "what high or low values commonly relate to, in one or two plain sentences. You only cover the "
        "tests you are given."
    ),
    tools=[], llm=llm, verbose=True, memory=False, max_iter=2, max_rpm=14, allow_delegation=False,
)

nutritionist = Agent(
    role="Nutritionist Agent",
    goal="Turn the flagged results and the curated food notes into a practical, mostly Indian home-food plan.",
    backstory=(
        "You are a nutritionist who prefers simple home-cooked food. You base every suggestion on the "
        "curated food notes you are given for each flagged result, and you make them practical: what to "
        "eat at breakfast, lunch, dinner and as snacks, and what to cut back on."
    ),
    tools=[], llm=llm, verbose=True, memory=False, max_iter=2, max_rpm=14, allow_delegation=False,
)

exercise_agent = Agent(
    role="Exercise Coach Agent",
    goal="Adapt the base daily routine to the flagged results, so the plan is safe and useful for this report.",
    backstory=(
        "You are a wellness coach who uses pranayama, yoga, cardio, strength training and meditation. You "
        "start from the base routine you are given and adjust intensity and choices to the flagged results "
        "(for example, gentler cardio when haemoglobin is low)."
    ),
    tools=[], llm=llm, verbose=True, memory=False, max_iter=2, max_rpm=14, allow_delegation=False,
)

verifier = Agent(
    role="Blood Report Verifier",
    goal=(
        "Only read the data once.\n"
        "You will be provided with a path to the file given by the user, "
        "read the data of the file provided by the user and use your knowledge "
        "to verify if the data is a blood report or not.\n"
    ),
    verbose=True,
    memory=False,
    backstory=(
        "You have experience with understanding a blood report in any format. "
        "You always read the blood report and then pass it to the senior doctor after verifying it."
    ),
    tools=[BloodTestReportTool()],
    llm=llm,
    max_iter=1,
    max_rpm=7,
    allow_delegation=False
)

# CBCVisualizer = Agent(
#     role="Cbc Visulaizer tool for better understanding of reports",
#     backstory="\n".join([
#         "When you weren’t coding new chart libraries in your spare time, you were in triage rooms watching trends save patients.",
#         "You combine your two passions—beautiful, interactive plots and rock-solid medical insights—to give clinicians an instant “big-picture” view of blood health.",
#     ]),
#     goal="Given a series of past CBC PDFs, extract each parameter and produce an interactive time-series chart of hemoglobin, WBC, platelets, etc., highlighting any highs or lows.\n"
#     "query: {query}",
#     llm=llm,
#     tools=[CBCTrendVisualizerTool()],
#     verbose=True,
#     memory=False,
#     max_iter=3,
#     max_rpm=7,
#     allow_delegation=False
# )