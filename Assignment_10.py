from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

image = Image.open("image.jpg")

texts = [
    "A dog playing in the park",
    "A person riding a bicycle",
    "A beautiful mountain landscape",
    "A cat sitting on a sofa"
]

inputs = processor(
    text=texts,
    images=image,
    return_tensors="pt",
    padding=True
)

outputs = model(**inputs)

logits_per_image = outputs.logits_per_image

probs = logits_per_image.softmax(dim=1)

predicted_index = torch.argmax(probs)

print("Predicted Description:")
print(texts[predicted_index])