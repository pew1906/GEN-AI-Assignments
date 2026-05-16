from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

prompts = [
    "Explain Artificial Intelligence.",
    "Explain Artificial Intelligence in simple words for children.",
    "Explain Artificial Intelligence with technical details.",
    "Write a creative story about Artificial Intelligence."
]

for prompt in prompts:

    result = generator(
        prompt,
        max_length=80,
        num_return_sequences=1
    )

    print("Prompt:")
    print(prompt)

    print("Generated Response:")
    print(result[0]["generated_text"])

    print("-----------------------------------")