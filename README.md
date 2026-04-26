# Therapist Assistant Agent

An AI agent that helps therapists document patient sessions. Given a session transcript, it generates a DAP progress note, retrieves similar cases from [MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) counseling dataset as clinical reference, and flags risk patterns across session history. Built with GPT-4o, LangChain, and persistent per-patient memory.

---

## Why this project

Therapists spend significant time on documentation, writing progress notes, tracking patterns across sessions, and finding reference examples from comparable cases. This project explores how an LLM agent can handle that documentation layer so the therapist stays focused on the clinical work.

It is not a chatbot for patients. The therapist is the user; patients are the subjects of the data.

---

## What the agent does

Given a session transcript, the agent runs three tools in sequence:

| Step | Tool | What it produces |
|---|---|---|
| 1 | `generate_dap_note` | Structured DAP progress note (Data, Assessment, Plan) |
| 2 | `retrieve_reference_cases` | 3 similar cases from MentalChat16K as reference |
| 3 | `flag_risk_patterns` | Pattern analysis across all prior sessions *(only runs when patient has 2+ sessions)* |

Results are saved to the patient's long-term record. The call pattern mirrors the Clinical Documentation Agent:

```python
state, summary = run_agent(transcript)
```

---

## How MentalChat16K is used

The dataset does two jobs:

| Field | Role |
|---|---|
| `input` | Source of session transcripts, passed directly into `run_agent()` |
| `input` + `output` | Searched by `retrieve_reference_cases` to surface comparable counseling exchanges |

Any of the 16,083 examples can be used as a patient session:

```python
PATIENT_IDX = 0          # change this to any index
example = dataset[PATIENT_IDX]
patient_id = f"MHC-{PATIENT_IDX}"

transcript = f"""Patient ID: {patient_id} | Prior sessions: {len(record.notes)}

{example['input']}"""

state, summary = run_agent(transcript)
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│              transcript (from MentalChat16K)             │
│         Patient ID: MHC-0 | Prior sessions: 0            │
│         [patient's description...]                       │
└──────────────────────────┬──────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   GPT-4o (with tools)  │  ← decides which tools to call
              └────────────┬───────────┘
                           │
          ┌────────────────┼────────────────────┐
          ▼                ▼                    ▼
  ┌──────────────┐  ┌─────────────────┐  ┌──────────────────┐
  │ generate_    │  │ retrieve_       │  │ flag_risk_       │
  │ dap_note     │  │ reference_cases │  │ patterns         │
  │              │  │ (keyword search │  │ (2+ sessions     │
  │ DAP format   │  │  over 1K cases) │  │  only)           │
  └──────┬───────┘  └─────────────────┘  └──────────────────┘
         │
         ▼
  ┌──────────────────┐
  │  patient_records │  ← long-term memory written after every session
  │  /MHC-0.json     │    (notes, themes, risk history, interventions)
  └──────────────────┘
```

### Two-tier memory

| Tier | Lifetime | Storage | Contents |
|---|---|---|---|
| **Short-term** | One `run_agent` call | RAM, `AgentState` | Session note being built, reference cases, risk analysis |
| **Long-term** | Permanent | `patient_records/{id}.json` | All session notes, recurring themes, risk history, interventions tried |

---

## Demo

The notebook walks through two sessions for the same patient:

**Session 1**, `PATIENT_IDX = 0`
- Agent calls `generate_dap_note` → structured DAP note
- Agent calls `retrieve_reference_cases` → 3 similar MentalChat16K exchanges

**Session 2**, same `patient_id`, next dataset row
- Agent calls `generate_dap_note` → second DAP note, saved to record
- Agent calls `retrieve_reference_cases` → updated references
- Agent calls `flag_risk_patterns` → scans both sessions for escalating concerns

**Step 12**, inspect `patient_records/MHC-0.json` to see what was written to long-term memory across both sessions.

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your API key
cp .env.example .env
# edit .env and paste your OPENAI_API_KEY

# 3. Run the notebook
jupyter notebook therapist_assistant.ipynb
```

The first cell loads MentalChat16K from HuggingFace (~46MB, cached after first run).

---

## Project structure

```
.
├── therapist_assistant.ipynb        # Main agent notebook
├── patient_records/                 # Auto-generated; one JSON per patient
├── requirements.txt
├── .env.example
├── README.md
└── NOTES.md                         # Future iteration plans
```

---

## Tech stack

- **LLM**: GPT-4o via `langchain_openai.ChatOpenAI`, `temperature=0`
- **Tool binding**: LangChain `@tool` decorator + `bind_tools(parallel_tool_calls=False)`
- **Dataset**: [MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) loaded via HuggingFace `datasets`
- **State tracking**: Pydantic `AgentState`, same pattern as Clinical Documentation Agent
- **Persistence**: Plain JSON files, one per patient

---

## Design decisions

**Therapist as user, not patient.** The agent handles documentation; the therapist makes all clinical judgments. There is a clear professional accountable for the patient's care.

**`run_agent(transcript)` not a chat interface.** A therapist doesn't need to ask the agent what to do in natural language, the task is always the same: given a session, produce a note. A single function call is simpler and more predictable than an open-ended conversation.

**DAP.** Psychotherapy progress notes use DAP (Data, Assessment, Plan).

**`retrieve_reference_cases` exists because the LLM alone isn't enough.** When a therapist sees a new presentation, they don't rely only on general knowledge, they draw on comparable cases they've encountered before. This tool gives the agent a version of that by treating MentalChat16K as a synthetic case library: after the DAP note is written, it searches 1,000 real counseling exchanges for similar presentations and surfaces how other counselors actually responded. This is the primary reason MentalChat16K is in the architecture at all, not just as a source of demo transcripts, but as a searchable reference corpus. Without it, the dataset would have no role beyond supplying example text.

**Reference cases after the DAP note.** `retrieve_reference_cases` runs in iteration 2, after the note is already written. This means reference cases inform the final summary but not the note itself. The fix, retrieving first and passing examples into `generate_dap_note`, is noted in [NOTES.md](NOTES.md) as a future improvement.

**Keyword retrieval, not embeddings.** Token-overlap scoring over 1,000 cases runs in milliseconds with no embedding model or vector DB. Good enough for a portfolio prototype; worth upgrading for production use.

**One JSON file per patient.** Human-readable, portable, and version-controllable. The patient ID is assigned by the therapist, the dataset row index is used in the demo as a convenient stand-in, but in real use the therapist would supply their own patient identifiers.

---

## Acknowledgments

- **MentalChat16K** dataset: Xu et al., *MentalChat16K: A benchmark dataset for conversational mental health assistance*, arXiv:2503.13509 (2025)
- Architecture pattern adapted from a Clinical Documentation Agent reference project (DAP notes, agentic tool-loop, Pydantic `AgentState`)

---

## Disclaimer

This is a research and portfolio project. It is not a medical device and is not approved for clinical use. Any deployment in real therapeutic settings would require HIPAA-compliant infrastructure, clinical validation, supervisory oversight, and explicit informed consent from patients.
