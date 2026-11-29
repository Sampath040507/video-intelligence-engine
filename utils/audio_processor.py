import yt_dlp
from pydub import AudioSegment #AudioSegment-Used by Pydub to load, manipulate and export audio files.
import os #Handles operating system operations such as creating directories and managing file paths.

DOWNLOAD_DIR = 'downloads' #Stores the folder name where downloaded audio files will be saved.
os.makedirs(DOWNLOAD_DIR,exist_ok = True)
#os.makedirs - creates a directory and DOWNLOAD_DIR - specifies the directory name.
#exist_ok=True means Python will not throw an error if the directory already exists.

def download_youtube_audio(url :str) ->str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    #you can refer to yt_dlp github to take help to draft the code.
    ydl_opts = {
        "format": "bestaudio/best",
            #bestaudio: Prefer the best available audio-only stream.
            #best: Fallback to the best available format if the preferred audio-only format isn't available.
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                    # This specifies which postprocessor yt-dlp should use.
                    # - FFmpegExtractAudio tells yt-dlp to use FFmpeg to extract or convert the downloaded audio. 
                    # - FFmpeg is a multimedia framework that can process, convert and manipulate audio and video.
                    # In simple terms: We are telling yt-dlp to use FFmpeg for audio conversion.
                "preferredcodec": "wav", #This specifies the desired output audio format.
                "preferredquality": "192", 
                # This specifies the preferred audio quality/bitrate for supported lossy output formats, such as MP3.
                # Important: Since you selected WAV, this setting does not meaningfully control WAV quality. WAV is generally uncompressed PCM audio, so its size and quality depend on parameters such as sample rate and bit depth. For WAV, you can simply omit preferredquality.
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        #When you create an object using this YoutubeDL class provided by the yt_dlp library, you are essentially creating a downloader configured with your preferences.
        # You can use this object (ydl) to download audio, extract information, and perform other operations.
        info = ydl.extract_info(url, download=True) #This is where the actual downloading happens.
        #url - The YouTube URL provided by the user.
        #download=True → Tells yt-dlp to download the media, rather than just extract its information.
        filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
        # FFmpeg has already converted the downloaded audio into WAV format. so far it is correct, However, prepare_filename() generates the filename using the original downloaded media information, so it may still return a .webm or .m4a filename. but remember FFmpeg has already converted the file, the actual file on your computer is: downloads/Python Tutorial.wav(say). If we return this filename directly, it won't match the actual converted file. Therefore, replace() changes the extension to .wav so that the returned filename exactly matches the converted audio file.
        #OR
        #filename = info["requested_downloads"][0]["filepath"]
    return filename

# print(download_youtube_audio("https://www.youtube.com/watch?v=XwaGW-x7hS0"))
# data = download_youtube_audio("https://www.youtube.com/watch?v=XwaGW-x7hS0")
#lengthy audio file >10min:
# data2 = download_youtube_audio("https://www.youtube.com/watch?v=SGP6Y0Pnhe4")



def convert_to_wav(input_path: str) -> str:
    #input_path represents the location of the audio or video file that you want to convert.
    #output:expected to return a string, which in this case will be the path of the converted WAV file.
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    # expected to return a string, which in this case will be the path of the converted WAV file.notice: [0] accesses the filename without its extension. [1] accesses the extension. and appends _converted.wav to it.
    audio = AudioSegment.from_file(input_path)
    #What does AudioSegment.from_file() do? It loads an audio or video file and creates an AudioSegment object from its audio content.
    audio = audio.set_channels(1).set_frame_rate(16000) #16khz
    #these operations are chained why?Python executes this from left to right:
        # 1. audio.set_channels(1) creates an audio segment with one channel.
        # 2. .set_frame_rate(16000) creates another audio segment with a sampling rate of 16 kHz.
        # 3. The final result is assigned back to audio.
    audio.export(output_path, format="wav") #It exports the audio data into a file.
    # output_path: Specifies where the file should be saved.
    # format="wav": Specifies the output format.
    return output_path

# print(convert_to_wav(data))
# standardized_full_data = convert_to_wav(data2)


# INCASE OF WHISPER MODEL RUNNING LOCALLY:
# def chunk_audio(wav_path : str , chunk_minutes : int = 10) -> list:
#     #wav_path: Path to the WAV audio file. (u can give that return output_path from above)
#     #chunk_minutes: Duration of each chunk in minutes. Its DEFAULT VALUE is 10 - uses this value if user doesn't pass any value in the parameter place.
#     audio = AudioSegment.from_wav(wav_path)
#     chunk_ms = chunk_minutes * 60 * 1000 

#     chunks = []

#     for i, start in enumerate(range(0,len(audio),chunk_ms)):
#         chunk = audio[start : start + chunk_ms]
#         chunk_path = f"{wav_path}_chunk_{i}.wav"
#         chunk.export(chunk_path , format = "wav")

#         chunks.append(chunk_path)
    
#     return chunks #return each chunk file's path

# # print(chunk_audio(standardized_full_data))


# #INCASE OF WHISPER API:
def chunk_audio(wav_path: str, max_size_mb: int = 20) -> list:

    audio = AudioSegment.from_wav(wav_path)# Load the WAV file
    audio = (audio .set_channels(1).set_frame_rate(16000).set_sample_width(2))  # Standardise audio properties
   
    max_size_bytes = max_size_mb * 1024 * 1024  # Maximum permitted chunk size    
    safe_size_bytes = int(max_size_bytes * 0.95) # Use 95% of the limit to leave a safety margin

    bytes_per_second = ( audio.frame_rate *  audio.channels * audio.sample_width)# Calculate the uncompressed WAV data size per second
    chunk_ms = int( (safe_size_bytes / bytes_per_second) * 1000 ) # Calculate chunk duration in milliseconds

    chunks = []

    # Split and export audio chunks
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