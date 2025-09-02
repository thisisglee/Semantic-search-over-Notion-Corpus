# LLM-APIs

Week 1 - LLM APIs

**Basic setup**

```python
#Create .env and set api key
OPENAI_API_KEY="api_key"

#install packages
pip install openai python-dotenv
```

Load .env

```python
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Access the keys using os.getenv()
api_key = os.getenv("MY_API_KEY")
```

Basic Prompt for chat gpt with .env

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Access the keys using os.getenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

response = client.responses.create(
    model="gpt-5",
    input="Write a one-sentence bedtime story about a unicorn."
)

print(response.output_text)

```

Install Jupyter Notebook

```python
pip install jupyter openai

#launch
jupyter notebook

#create file via notebook
```