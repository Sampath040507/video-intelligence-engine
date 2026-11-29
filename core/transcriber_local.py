import whisper
import os

WHISPER_MODEL_OPENAI = os.getenv("WHISPER_MODEL", "small") #here second parameter is DEFAULT VALUE
#here LHS is just a variable name - u can use any case but uppercase for configuration variables makes your code more understandable 

_model = None

def model_load():
    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL_OPENAI} ...")
        _model = whisper.load_model(WHISPER_MODEL_OPENAI)
        print("Whisper model loaded.")
    return _model

#if you want to work on code more and logic is to have user choosing the task
# def transcribe_chunk(chunk_path: str, flag:bool = False) ->str:
#     model = model_load()
#     perf = "translate" if flag else "transcribe" #ternary operator
#     result = model.transcribe(chunk_path, task=perf)
#     return result['text']

# def transcribe_all(chunks: list, flag_:bool = False )-> str:
#     full_transcript=""
#     for i, chunk in enumerate(chunks):
#         print(f"Transcribing chunk {i + 1}:")
#         text =  transcribe_chunk(chunk_path = chunk, flag = flag_)
#         full_transcript += text +" "
#     print("Transcription complete")
#     return full_transcript


#when task is translate always:
def transcribe_chunk(chunk_path: str) -> str:
    model = model_load()
    result = model.transcribe(chunk_path, task="translate")
    return result["text"]


def transcribe_all(chunks: list) -> str:
    full_transcript = ""
    for i, chunk in enumerate(chunks):
        print(f"Translating chunk {i + 1}/{len(chunks)}:")
        text = transcribe_chunk(chunk_path=chunk)
        full_transcript += text + " "
    print("Transcription complete")

    return full_transcript.strip()