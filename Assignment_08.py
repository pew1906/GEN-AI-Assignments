from gtts import gTTS
import os

text = """
Artificial Intelligence is transforming the future of technology.
Text to speech systems can generate realistic human voices.
"""

tts = gTTS(text=text, lang='en')

tts.save("generated_speech.mp3")

print("Speech Generated Successfully")