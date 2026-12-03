"""Entry point for the Hugging Face Space (Gradio SDK).

The Space runs `python app.py`. This serves the FastAPI API (/health, /analyze)
on port 7860, with a small Gradio page at / so the Space has a home screen.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "Blood_Test_Analysis")
sys.path.insert(0, PKG)
os.chdir(PKG)  # the API saves uploads to ./data and imports its modules by short name

# Hugging Face turns on Gradio's server-side rendering, which starts a Node server
# that grabs port 7860 before our API can. This app doesn't need SSR, so switch it off.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
import uvicorn

# ZeroGPU Spaces expect at least one @spaces.GPU function. This app runs on CPU
# (the LLM work happens on Groq), so this one only exists to satisfy that check.
try:
    import spaces

    @spaces.GPU
    def _gpu_check():
        return "ok"
except ImportError:  # running locally without the `spaces` package
    pass
from main import app as api  # FastAPI app with /health and /analyze

with gr.Blocks(title="Blood Report Analyzer API") as ui:
    gr.Markdown(
        "## Blood Report Analyzer API\n"
        "FastAPI + CrewAI backend for the blood report demo on "
        "[anjalik112.github.io](https://anjalik112.github.io/#lab-blood).\n\n"
        "- `GET /health`\n"
        "- `POST /analyze` (multipart form: `file` = PDF, `query` = text)\n"
        "- Interactive API docs: [/docs](/docs)"
    )

app = gr.mount_gradio_app(api, ui, path="/", ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
