# Message Notification Router Solution

Build an AI-powered system for WhatsApp that decides which messages deserve immediate attention (`notify`), which should wait (`digest`), and which should be muted (`mute`).

## Architecture Overview

```text
code/
├── config/
│   └── settings.py           # Configuration, enums, auto-detection target logic
├── cache/
│   ├── media_cache.json      # OCR & ASR persistent cache
│   └── llm_cache.json        # Structured LLM response cache
├── pipeline/
│   ├── context_builder.py    # Merges user stats, group metadata, business history & daily load
│   ├── multimodal.py         # EasyOCR vision text extraction & Whisper ASR voice note transcription
│   ├── retrieval.py          # Semantic & metadata retrieval over message_history.csv + reactions
│   ├── safety.py             # Deterministic scam, phishing, prompt injection & risk overrides
│   ├── router.py             # Provider-agnostic LLM router & calibrated offline rule engine
│   └── calibration.py        # Confidence calibration & strict 6-column output schema guard
├── prompts/
│   └── router_prompt.py      # Structured JSON prompt templates
├── run.py                    # Main single entrypoint (reads dataset/test.csv or messages.csv -> output.csv)
├── evaluate.py               # Evaluation benchmark harness on sample_messages.csv
└── README.md                 # System documentation & usage
```

---

## Setup & Prerequisites

Python 3.10+ is required.

Install dependencies:
```bash
pip install pandas numpy scikit-learn easyocr openai-whisper pydub python-dotenv google-genai openai
```

---

## Environment Variables (Optional for Online LLM Routing)

The system operates 100% offline with zero API keys using local EasyOCR + Whisper + heuristic rule engine. To enable online LLM routing, set any of the following environment variables:

```bash
export GEMINI_API_KEY="your-gemini-key"
# or
export OPENAI_API_KEY="your-openai-key"
```

---

## Execution Commands

### 1. Run Predictions (Target Auto-Detection)
To run predictions on `dataset/test.csv` (if present) or `dataset/messages.csv` and generate `dataset/output.csv`:

```bash
python code/run.py
```

### 2. Run Evaluation Benchmark
To evaluate the pipeline against `sample_messages.csv` (computes Action Accuracy, Message Type Accuracy, Evidence Overlap, and Calibration ECE):

```bash
python code/evaluate.py
```

---

## Output Contract Compliance

`dataset/output.csv` strict schema:
- `message_id`: incoming message ID
- `action`: `notify` | `digest` | `mute`
- `message_type`: `personal` | `urgent` | `event` | `payment` | `business_update` | `promotion` | `greeting` | `forward` | `spam` | `scam` | `unknown`
- `reason`: concise human-readable explanation
- `confidence`: float between 0.0 and 1.0
- `evidence_message_ids`: semicolon-separated real message IDs from `message_history.csv` or `none`
