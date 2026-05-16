from diffusers import StableDiffusionPipeline
import torch
import matplotlib.pyplot as plt

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)

pipe = pipe.to("cuda")

prompt = "A futuristic smart city at sunset with flying cars"

image = pipe(prompt).images[0]

plt.imshow(image)

plt.axis("off")

plt.show()

image.save("generated_image.png")