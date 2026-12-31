# BAWA AI — Offline Personal Assistant

A fully offline Windows desktop AI assistant powered by **Ollama** (`phi4-mini`), **Python Tkinter**, and **SQLite**. No internet connection or cloud APIs are used.

## Features

- **Offline AI Chat**: Connects exclusively to `http://localhost:11434` using the official `ollama` Python library and `phi4-mini`.
- **Streaming Responses**: Tokens appear live while keeping the UI responsive using a background thread and a thread-safe queue.
- **Persistent Memory**: All messages and timestamps are stored locally in `data/bawa.db` (SQLite) and restored on startup.
- **Bounded Context**: Sends the most recent 20 messages to Ollama to prevent excessive memory usage.
- **Dark-Themed GUI**: Clean Tkinter interface with connection status, model indicator, Clear Chat, and Stop button.

## Project Structure

```
BAWA-AI/
├── main.py            # Tkinter desktop GUI
├── ai_engine.py       # Local Ollama streaming client
├── memory.py          # SQLite conversation memory
├── requirements.txt   # Python dependencies
├── README.md
└── data/
    └── bawa.db        # Created automatically on first run
```

## Setup & Usage (Windows 11)

1. Ensure **Ollama** is running and `phi4-mini` is installed:
   ```powershell
   ollama list
   ```
2. Open a terminal inside `BAWA-AI` and activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. (Only if setting up from scratch) Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Launch **BAWA AI**:
   ```powershell
   python main.py
   ```

## Shortcuts

- **Enter**: Send message
- **Shift + Enter**: Insert a new line
- **Stop**: Interrupt the current response
- **Clear Chat**: Delete saved conversation history from `data/bawa.db`
