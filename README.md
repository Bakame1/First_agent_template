---
title: First Agent Template
emoji: ⚡
colorFrom: pink
colorTo: yellow
sdk: gradio
sdk_version: 6.15.1
python_version: "3.12"
app_file: app.py
pinned: false
tags:
- smolagents
- agent
- agent-course
---

# First Agent Template

A Gradio agent built with `smolagents`. It can search public Hugging Face models,
check their metadata and licenses, estimate GPU memory, and look up current weather.

## Run locally

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone the repository and enter its folder:

   ```sh
   git clone https://github.com/Bakame1/First_agent_template.git
   cd First_agent_template
   ```

3. Install dependencies:

   ```sh
   uv sync
   ```

4. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` using a key from
   [Google AI Studio](https://aistudio.google.com/apikey).
   `.env` is git-ignored; never commit your API key.
5. Start the app:

   ```sh
   uv run python app.py
   ```

6. Open the local URL printed in the terminal, usually `http://127.0.0.1:7860`.

## Try it

**Model research**

> Find a French text-generation model for an 8 GB GPU. Check its license and parameter count, estimate its 4-bit memory use, and tell me whether it should fit.

**Weather**

> What's the current weather in Paris, France? Summarize the temperature, conditions, and wind.

The weather tool uses Open-Meteo and needs no API key. GPU memory results are
rough estimates, not guarantees. The tools require an internet connection.
