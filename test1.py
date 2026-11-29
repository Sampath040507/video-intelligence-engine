from utils.audio_processor import process_input
# from core.transcriber_local import transcribe_all
from core.transcriber_api import transcribe_all


source = "https://www.youtube.com/watch?v=mtiOK2QG9Q0"

chunks = process_input(source)
print(transcribe_all(chunks))