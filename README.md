# Video Intelligence Engine

An AI-powered video and meeting assistant that transforms YouTube videos and local audio/video files into structured summaries, action items, key decisions, open questions, and an interactive Q&A experience powered by Retrieval-Augmented Generation (RAG).

## Overview

Video Intelligence Engine processes audio from YouTube videos and locally stored audio/video files to extract meaningful information from conversations, lectures, interviews, and meetings.

The application uses Whisper for audio processing and translation, LangChain's LCEL for orchestrating LLM workflows, OpenAI models for summarization and information extraction, ChromaDB for vector storage, and RAG for contextual question answering.

The project was developed in three phases, progressively transforming audio/video content into an interactive AI-powered assistant.

## Tools & Technologies

| Category | Technologies / Tools |
|---|---|
| Programming Language | Python |
| AI Orchestration | LangChain, LCEL |
| Language Models | OpenAI Chat Models |
| Speech Processing | OpenAI Whisper API, Local Whisper |
| Audio Processing | Pydub, FFmpeg, yt-dlp |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | OpenAI Embeddings (`text-embedding-3-small`) |
| Vector Database | ChromaDB |
| Retrieval-Augmented Generation | LangChain Retrievers, RAG |
| User Interface | Streamlit |
| Environment Management | Python Virtual Environment, python-dotenv |
| Containerization | Docker |
| PDF Generation | ReportLab, FPDF2 |
| Development Environment | Python, VS Code |

## Table of Contents

- [Project Workflow](#project-workflow)
- [Project Structure](#project-structure)
- [Phase 1 -- Audio Processing and Information Extraction](#phase-1--audio-processing-and-information-extraction)
  - [Step 1 -- Audio Processing](#step-1--audio-processing)
  - [Step 2 -- AI Transcription](#step-2--ai-transcription)
  - [Step 3 -- Translation](#step-3--translation)
  - [Step 4 -- Summarization](#step-4--summarization)
  - [Step 5 -- Information Extraction](#step-5--information-extraction)
- [Phase 2 -- Retrieval-Augmented Generation](#phase-2--retrieval-augmented-generation)
- [Step 6 -- Integrating the Components](#step-6--integrating-the-components)
- [Phase 3 -- Streamlit Interface](#phase-3--streamlit-interface)
- [Alternative Implementations](#alternative-implementations)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Future Improvements](#future-improvements)

---

## Project Workflow

The project was developed in three phases:

### Phase 1 -- Audio Processing and Information Extraction

The first phase focuses on converting audio/video content into text and extracting useful information from the resulting transcript.

1. Audio processing and preparation.
2. AI-powered transcription.
3. Translation for language-specific requirements.
4. Transcript summarization.
5. Extraction of action items, key decisions, and open questions.

### Phase 2 -- Retrieval-Augmented Generation (RAG)

The second phase introduces a RAG pipeline that allows users to interact with the meeting transcript through natural language questions.

The transcript is split into smaller chunks, converted into embeddings, and stored in ChromaDB. Relevant transcript chunks are retrieved when a question is asked, and the language model generates an answer grounded in the retrieved context.

### Phase 3 -- Streamlit User Interface

The final phase integrates the functionality into a Streamlit web application, allowing users to process audio/video files, view generated results, and interact with the transcript through a conversational interface.

---

## Project Structure

```text
video-intelligence-engine/
│
├── core/
│   ├── extractor.py
│   ├── extractor_updated.py
│   ├── rag_engine.py
│   ├── summarizer.py
│   ├── test.txt
│   ├── transcriber_api.py
│   ├── transcriber_local.py
│   └── vector_store.py
│
├── utils/
│   └── audio_processor.py
│
├── app.py
├── main.py
├── test1.py
├── test2.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Phase 1 -- Audio Processing and Information Extraction

### Step 1 -- Audio Processing

**File: `utils/audio_processor.py`**

This module handles audio acquisition and preparation before transcription.

- Downloads audio from YouTube URLs using `yt-dlp`.
- Converts locally stored audio/video files into WAV format using Pydub and FFmpeg.
- Standardizes audio to mono, 16 kHz, and 16-bit PCM.
- Splits audio into smaller chunks based on a maximum file size to accommodate transcription API requirements.

The `process_input()` function acts as the entry point for audio processing. It detects whether the supplied input is a URL or a local file, processes it accordingly, and returns the generated audio chunks.

### Step 2 -- AI Transcription

**File: `core/transcriber_api.py`**

This module uses the OpenAI audio API to process audio chunks and generate English text.

- Processes audio chunks individually.
- Uses the OpenAI audio translation endpoint.
- Combines the results into a single text output.

The current implementation uses the audio translation endpoint, which translates the audio into English rather than simply transcribing it in its original language.

The transcription model can be configured through the `WHISPER_MODEL` environment variable, with `whisper-1` used by default.

### Step 3 -- Translation

**Translation is not implemented as a separate pipeline stage at present.**

Although the current Whisper API and local Whisper implementations use translation functionality to produce English output, a dedicated translation component could be introduced when more language-specific requirements arise.

For example, if the transcription or translation quality for a particular language is inadequate, language-specific APIs such as Sarvam AI could be explored for languages such as Hindi.

The appropriate transcription and translation services can be selected depending on the language, accuracy requirements, and application needs.

### Step 4 -- Summarization

**File: `core/summarizer.py`**

This module generates a concise, structured summary of the transcript and a professional title for the processed recording.

The summarization pipeline uses a Map-Reduce-style approach:

1. **Map:** The transcript is split into smaller chunks using `RecursiveCharacterTextSplitter`. Each chunk is independently summarized.
2. **Reduce:** The individual summaries are combined and passed to the LLM to generate a final consolidated summary.

This approach helps handle lengthy transcripts without sending the entire transcript in a single LLM request.

The module also includes a title-generation function that produces a short professional title based on the transcript.

### Step 5 -- Information Extraction

The application extracts three categories of information from the transcript:

- **Action Items:** Tasks, responsible individuals, and deadlines when mentioned.
- **Key Decisions:** Decisions made during the meeting.
- **Open Questions:** Unresolved questions and topics requiring follow-up.

#### `core/extractor.py`

The initial implementation uses individual LCEL chains for extracting action items, key decisions, and unresolved questions.

Each extraction task is handled by a separate prompt and chain, which processes the transcript and returns the requested information.

#### `core/extractor_updated.py`

The updated implementation introduces a chunk-based Map-Reduce extraction approach for handling lengthy transcripts.

- Splits the transcript into smaller chunks.
- Extracts relevant information from each chunk.
- Combines the extracted information.
- Consolidates duplicate entries and preserves relevant details.

The updated implementation also includes instructions to avoid inventing tasks, owners, deadlines, decisions, or unanswered questions.

<text>The two extraction implementations offer different approaches depending on the transcript length and extraction requirements. The original implementation in `extractor.py` processes the transcript directly, while `extractor_updated.py` is designed to handle lengthy transcripts through chunk-based extraction and consolidation. Either implementation can be used depending on the application requirements, with the corresponding imports and function calls adjusted in `main.py`.</text>

---

## Phase 2 -- Retrieval-Augmented Generation (RAG)

This phase enables users to ask questions about the processed recording and receive answers grounded in the transcript.

### `core/vector_store.py`

This module handles transcript chunking, embedding generation, and vector storage using ChromaDB.

- Splits the transcript into smaller chunks.
- Creates document objects containing transcript chunks and metadata.
- Generates embeddings using OpenAI's `text-embedding-3-small`.
- Stores the documents and embeddings in ChromaDB.
- Supports loading an existing persisted vector store.
- Provides a retriever for similarity-based retrieval.

The vector store is configured to persist its data locally, allowing the stored transcript embeddings to be loaded again.

### `core/rag_engine.py`

This module implements the RAG pipeline using LangChain Expression Language (LCEL).

The workflow:

1. Retrieves relevant transcript chunks using a similarity-based retriever.
2. Formats the retrieved documents into context.
3. Passes the context and user question to the prompt.
4. Invokes the language model.
5. Returns the generated answer.

The prompt instructs the model to answer only using the retrieved transcript context and to indicate when the information is not available in the transcript.

The module supports both building a RAG chain from a new transcript and loading a RAG chain from an existing persisted vector store.

---

## Step 6 -- Integrating the Components

**File: `main.py`**

The main orchestration module connects the audio processing, transcription, summarization, information extraction, and RAG components.

The `run_pipeline()` function accepts a YouTube URL or local audio/video file path and executes the workflow.

The pipeline:

1. Processes the input and generates audio chunks.
2. Translates the audio into English text using the configured transcription implementation.
3. Generates a meeting title.
4. Summarizes the transcript.
5. Extracts action items.
6. Extracts key decisions.
7. Extracts unresolved questions.
8. Builds the RAG chain using the transcript.
9. Returns the results in a dictionary.

The module also includes a command-line interface that displays the generated results and allows users to interact with the transcript through a continuous RAG-based question-answering loop.

---

## Phase 3 -- Streamlit User Interface

**File: `app.py`**

The Streamlit application provides a web-based interface for interacting with the AI Video/Meeting Assistant.

The interface includes:

- Authentication using username and password.
- Audio/video input for processing.
- Meeting title and summary presentation.
- Action items, key decisions, and open questions.
- Interactive transcript-based question answering.
- Export functionality for generated results.
- Application configuration and status information.

The Streamlit interface provides an accessible way to use the application's capabilities without interacting directly with the command-line interface.

---

## Alternative Implementations

### Whisper API vs Local Whisper

The project includes two transcription/translation implementations.

#### `core/transcriber_api.py`

Uses the OpenAI audio API to process audio chunks and return English text.

- Requires an OpenAI API key.
- Audio processing is handled through the API.
- Does not require downloading or loading a local Whisper model.

#### `core/transcriber_local.py`

Uses the locally installed Whisper model through the `openai-whisper` Python package.

- Downloads and loads a Whisper model locally.
- Processes audio chunks without sending them to the Whisper API.
- Requires local computational resources, including CPU or GPU resources depending on the environment.

The API-based and local implementations can be selected depending on available resources, performance requirements, and transcription or translation quality. Switching between them requires updating the relevant imports and function calls in `main.py`.

Language-specific transcription and translation services may also be explored if Whisper does not provide satisfactory results for a particular language.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Sampath040507/video-intelligence-engine.git
cd video-intelligence-engine
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows Command Prompt:**

```bash
venv\Scripts\activate
```

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Install FFmpeg

FFmpeg is required for audio processing and conversion.

Install FFmpeg separately and ensure it is available through your system PATH.

`ffmpeg-python` is a Python wrapper and does not install the FFmpeg executable itself.

### 6. Configure Environment Variables

Create a `.env` file in the root directory of the project.

```env
OPENAI_API_KEY=your_openai_api_key
WHISPER_MODEL=whisper-1
```

Replace the placeholder with your own API key.

### 7. Run the CLI Application

```bash
python main.py
```

Enter a YouTube URL or the path to a locally stored audio/video file.

The application generates the summary and extracted information and then provides an interactive RAG-based question-answering session.

### 8. Run the Streamlit Application

```bash
streamlit run app.py
```

The application can then be accessed through the local URL provided by Streamlit.

---

## Configuration

### OpenAI API Key

The project uses OpenAI services for language-model responses, embeddings, and API-based audio translation.

Configure the API key using the `OPENAI_API_KEY` environment variable.

### Language Models

The project currently uses a configured OpenAI chat model in the summarization, extraction, and RAG workflows.

The model can be changed based on availability, cost, performance, and the requirements of the application.

### Whisper Model

The API-based implementation defaults to `whisper-1`.

The local Whisper implementation supports locally loaded Whisper models, with the model name configurable through the code or environment configuration.

### ChromaDB

The vector store is configured to persist its data locally.

The collection name and persistence directory are defined in `core/vector_store.py`.

---

## Future Improvements

- **Language-Specific Transcription and Translation:** Explore APIs such as Sarvam AI or other language-specific services when Whisper does not provide satisfactory results for particular languages.
- **Improved RAG Retrieval:** Explore alternative retrieval strategies such as MMR, hybrid search, reranking, and query transformation.
- **RAG Evaluation:** Evaluate retrieval and generation quality using appropriate evaluation frameworks.
- **Improved Chunking:** Experiment with chunk sizes, overlap, and transcript-aware segmentation.
- **Structured Extraction:** Generate structured outputs for action items, decisions, and unresolved questions.
- **UI Enhancements:** Improve the Streamlit experience with additional controls and result visualization.
- **Deployment:** Explore cloud deployment and scalable infrastructure for larger workloads.

---

## License

This project is intended for learning, experimentation, and further development of AI-powered video and meeting assistant applications.
</text>

### A few accuracy notes I deliberately incorporated

- <text weight="medium">I did not describe the translation stage as entirely absent.</text> Your current `transcriber_api.py` calls `client.audio.translations.create()`, and the local Whisper implementation uses `task="translate"`. So English translation is already occurring through those implementations. What is not implemented is a separate, configurable language-specific translation stage such as a dedicated Sarvam-based pipeline.
- <text weight="medium">`extractor_updated.py` is presented as the more scalable alternative</text> for lengthy transcripts, not as universally better in every situation.
- <text weight="medium">The RAG pipeline is described as transcript-grounded question answering</text>, not as a guarantee that every answer is factually correct.
- <text weight="medium">The README doesn't claim that local Whisper is necessarily better, cheaper, or faster.</text> The choice is based on resource availability and requirements.
- <text weight="medium">I included Docker as a technology</text>, but the Getting Started section uses the Python and Streamlit setup, which is easier for someone exploring your repository. Docker instructions could be added separately if you want to make Docker deployment a prominent feature.

<text color="success" weight="medium">My recommendation: use this version.</text> It presents the project as a progressively developed application, explains the alternatives in your code, and separates what is implemented from what you intend to improve.
