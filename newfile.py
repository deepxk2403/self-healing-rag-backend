from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="your-openrouter-api-key-here"
)

stream = client.chat.completions.create(
    model="openai/gpt-oss-20b:free",
    messages=[
        {
            "role": "user",
            "content": "How many r's are in the word 'strawberrrry'?"
        }
    ],
    stream=True,
    stream_options={"include_usage": True}
)

response = ""
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        content = chunk.choices[0].delta.content
        response += content
        print(content, end="", flush=True)

    if chunk.usage:
        print(f"\nReasoning tokens: {chunk.usage.completion_tokens_details}")