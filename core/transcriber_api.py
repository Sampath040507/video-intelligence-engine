import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

WHISPER_MODEL_OPENAI = os.getenv("WHISPER_MODEL", "whisper-1")

client = OpenAI()


def transcribe_chunk(chunk_path: str) -> str:
    with open(chunk_path, "rb") as audio_file:
        result = client.audio.translations.create(
            model=WHISPER_MODEL_OPENAI,
            file=audio_file
        )
    return result.text


def transcribe_all(chunks: list) -> str:
    full_transcript = ""

    for i, chunk in enumerate(chunks):
        print(f"Translating chunk {i + 1}:")
        text = transcribe_chunk(chunk_path=chunk)
        full_transcript += text + " "
    print("Translation complete")
    
    return full_transcript.strip()

