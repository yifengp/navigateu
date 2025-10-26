from openai import OpenAI
import requests
client = OpenAI()

from bs4 import BeautifulSoup
import re

# to save token
target_url ="https://owasp.org/www-project-top-ten/"

resp = requests.get(target_url, timeout = 30, headers = {"User-Agent": "Mozilla/5.0"})
resp.raise_for_status()

#clean
soup = BeautifulSoup(resp.text, "html.parser")
for tag in soup(["script", "style","noscript"]):
    tag.decompose()
text = soup.get_text(" ", strip = True)

response = client.responses.create(
    model="gpt-5-nano",
    input=[
        {
            "role": "user",
            "content": [                
                {
                    "type": "input_text",
                    "text": "https://owasp.org/www-project-top-ten/"
                },
                {
                    "type": "input_text",
                    "text": "What is the name of No.5 risk on 2021 Top 10 list?",
                },
                {"type": "input_text","text": text[:80000]}

            ]
        }
    ]
)
print("web Q: What is the name of No.5 risk on 2021 Top 10 list?")
print("web answer:", response.output_text)

print(f"x"*50)