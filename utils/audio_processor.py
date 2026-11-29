import yt_dlp
from pydub import AudioSegment
import os

DOWNLOAD_DIR = 'downloads'
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
    return filename


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


# LOCAL WHISPER MODEL IMPLEMENTATION:
# def chunk_audio(wav_path : str , chunk_minutes : int = 10) -> list:
#     #wav_path: Path to the WAV audio file. (u can give that return output_path from above)
#     #chunk_minutes: Duration of each chunk in minutes. Its DEFAULT VALUE is 10 - uses this value if user doesn't pass any value in the parameter place.
#     audio = AudioSegment.from_wav(wav_path)
#     chunk_ms = chunk_minutes * 60 * 1000 
#
#     chunks = []
#
#     for i, start in enumerate(range(0,len(audio),chunk_ms)):
#         chunk = audio[start : start + chunk_ms]
#         chunk_path = f"{wav_path}_chunk_{i}.wav"
#         chunk.export(chunk_path , format = "wav")
#
#         chunks.append(chunk_path)
#     
#     return chunks #return each chunk file's path
#
# # print(chunk_audio(standardized_full_data))


# WHISPER - API IMPLEMENTATION:
def chunk_audio(wav_path: str, max_size_mb: int = 20) -> list:
    audio = AudioSegment.from_wav(wav_path)
    audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)

    max_size_bytes = max_size_mb * 1024 * 1024
    safe_size_bytes = int(max_size_bytes * 0.95)

    bytes_per_second = audio.frame_rate * audio.channels * audio.sample_width
    chunk_ms = int((safe_size_bytes / bytes_per_second) * 1000)

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
