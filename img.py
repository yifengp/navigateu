from dotenv import load_dotenv
load_dotenv() 

import os
from openai import OpenAI
# testings testins

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("please set it to your .env file")
client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))

response = client.responses.create(
    model="gpt-5-nano",
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Which two teams are those, and when did they most recently meet?",
                },
                {
                    "type": "input_image",
                    "image_url": "https://img.mlbstatic.com/mlb-images/image/upload/t_16x9/t_w1024/v1761245988/mlb/gfjbyeekkthlazm1uvhi"
                }
            ]
        }
    ]
)
print("impage Q: Which two teams are those, and when did they most recently meet?")
print("image answer:", response.output_text)

print(f"x"*50)