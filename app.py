import datetime
import os
from pathlib import Path

import pytz
import requests
import yaml
from dotenv import load_dotenv
from smolagents import CodeAgent, OpenAIModel, tool
from tools.final_answer import FinalAnswerTool

from Gradio_UI import GradioUI

load_dotenv(Path(__file__).resolve().with_name(".env"))

# Below is an example of a tool that does nothing. Amaze us with your creativity !
@tool
def my_custom_tool(arg1:str, arg2:int)-> str: #it's import to specify the return type
    #Keep this format for the description / args / args description but feel free to modify the tool
    """A tool that does nothing yet 
    Args:
        arg1: the first argument
        arg2: the second argument
    """
    return "What magic will you build ?"

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that fetches the current local time in a specified timezone.
    Args:
        timezone: A string representing a valid timezone (e.g., 'America/New_York').
    """
    try:
        # Create timezone object
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"The current local time in {timezone} is: {local_time}"
    except Exception as e:
        return f"Error fetching time for timezone '{timezone}': {str(e)}"


final_answer = FinalAnswerTool()

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise RuntimeError("GEMINI_API_KEY is missing. Add it to the project's .env file.")

model = OpenAIModel(
    model_id="gemini-3.1-flash-lite",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=gemini_api_key,
    max_tokens=2096,
    temperature=0.5,
)

with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)
    
agent = CodeAgent(
    model=model,
    tools=[final_answer], ## add your tools here (don't remove final answer)
    max_steps=6,
    planning_interval=None,
    prompt_templates=prompt_templates
)


GradioUI(agent).launch()