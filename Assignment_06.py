from transformers import pipeline
from PIL import Image
import matplotlib.pyplot as plt

model = pipeline(
    "image-to-image",
    model="cyclegan-johnson/style_monet_cyclegan"
)

input_image = Image.open("input.jpg")

output = model(input_image)

generated_image = output[0]["image"]

plt.imshow(generated_image)

plt.axis("off")

plt.show()

generated_image.save("stylized_output.jpg")