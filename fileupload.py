from openai import OpenAI
client = OpenAI()

file = client.files.create(
    file=open("INF1005H F25 Course Outline v1.0.pdf", "rb"),
    purpose="user_data"
)

response = client.responses.create(
    model="gpt-5",
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_id": file.id,
                },
                {
                    "type": "input_text",
                    "text": "What is main topic of this pdf? how many ddls are mentioned in the pdf?",
                },
            ]
        }
    ]
)
print("file upload Q: What is main topic of this pdf? how many ddls are mentioned in the pdf?")
print("file upload answer:", response.output_text)

print(f"x"*50)
