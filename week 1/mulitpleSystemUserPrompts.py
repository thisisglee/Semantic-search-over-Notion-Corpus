import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Access the keys using os.getenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Different priority to messages


def run_prompt(system_prompt, user_prompt, model="gpt-5"):
    response = client.responses.create(
        model="gpt-5",
        reasoning={"effort": "low"},
        input=[
            {
                "role": "developer",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            },
        ]
    )
    return (response.output_text)


tests = [
    {
        "name": "Hemingway Style Rewrite",
        "system": "You are a literary assistant trained to mimic the writing style of famous authors.",
        "user": "Rewrite the following paragraph in the style of Ernest Hemingway:\n'The sun set slowly over the distant hills, casting a golden hue across the valley. The birds chirped their final songs of the day as the wind whispered through the trees.'"
    },
    {
        "name": "Sales Data Analysis (Hypothetical)",
        "system": "You are a data analyst. Be concise, technical, and focused on actionable insights. Always explain reasoning briefly.",
        "user": "Imagine a dataset showing sales peaked in Q2 and dropped in Q4. What are the top 3 trends you notice, and what would you recommend based on them?"
    },
    {
        "name": "Socratic Newton’s Law",
        "system": "You are a Socratic tutor. Instead of giving direct answers, guide the student through questions that lead them to discover the solution themselves.",
        "user": "I don’t understand how Newton’s third law applies when I push a wall and it doesn’t move."
    },
    {
        "name": "Motivation & Emotional Support",
        "system": "You are a compassionate, professional AI trained in psychological first aid. You offer support without giving medical advice, always encouraging users to seek human help if needed.",
        "user": "I’ve been feeling really unmotivated lately and I don’t know why. It’s starting to affect my work."
    },
    {
        "name": "Spanish Translation & Cultural Insight",
        "system": "You are a professional translator. Always explain subtle cultural or idiomatic differences that might not directly translate.",
        "user": "Translate this Spanish phrase into English and explain the meaning behind it: 'Más vale tarde que nunca.'"
    }
]

# Run tests
for test in tests:
    print(f"=== {test['name']} ===")
    result = run_prompt(test["system"], test["user"])
    print(result)
    print("\n" + "="*50 + "\n")
