import os
from dotenv import load_dotenv
import getpass
from langchain.chat_models import init_chat_model

# Load environment variables from .env file
load_dotenv()

# Access the keys using os.getenv()
api_key = os.getenv("OPENAI_API_KEY")
os.environ[api_key] = getpass.getpass("Enter API key for OpenAI: ")


model = init_chat_model("gpt-5", model_provider="openai")

model.invoke("Hello, world!")
