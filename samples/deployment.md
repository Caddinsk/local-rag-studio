# Deployment & Local LLM Setup

## Running Offline (Zero API Key)
Run `python app.py --ingest samples/` and open `http://127.0.0.1:8765`.
By default, the **Offline Extractive** mode answers using grounded citations directly from the hybrid retrieval engine.

## Connecting to Ollama Local
Start Ollama locally (`ollama run llama3.2`) and select **Ollama Local** in the header dropdown.
Requests are sent to `http://localhost:11434/v1/chat/completions` with zero data leaving your machine.

## Connecting to OpenAI, Gemini, or OpenRouter
Select the provider in the top bar, pick your model (e.g. `gpt-4o-mini` or `gemini-2.5-flash`), and provide your API key (or export `OPENAI_API_KEY`).
