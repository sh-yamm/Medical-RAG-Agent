# Medical-RAG-Agent

**A grounded GenAI micro-service for HCC risk-adjustment chart review.** Ask whether a diagnosis is supported in a patient's
note; get back schema-validated JSON with **MEAT evidence** (Monitor / Evaluate / Assess / Treat), **inline citations** to the
exact chunk, **ICD-10/HCC codes that come only from a lookup tool**, a computed **confidence**, **missing-information** list and
a **human-review** signal. When the corpus can't support an answer, it **refuses instead of guessing**.

> All documents, codes, HCC labels and pharmacy data are **synthetic / mock**. No real PHI. HCC labels are illustrative, not CMS data.

**Input is just a natural-language question.** If it names a patient the way the notes do ("P-102"), that ID is read from
the text and retrieval is restricted to that patient's note, so one patient's evidence never appears in another's answer.
Questions about the coding rules ("What does MEAT stand for?") need no patient at all.

**New to medical coding or RAG?** Read the [plain-English walkthrough](#plain-english-walkthrough) at the end. It explains
every term as it appears.

## Submission deliverables (RAAPID Applied AI Engineer take-home)

| Deliverable | Where |
|---|---|
| Task 1 code / repository | this repo |
| Task 1 architecture note (2 pages) | [docs/architecture_note.md](docs/architecture_note.md) · [PDF](deliverables/Task1_Architecture_Note.pdf) |
| Task 2 written answers (2 pages) | [docs/task2_answers.md](docs/task2_answers.md) · [PDF](deliverables/Task2_Written_Answers.pdf) |
| Supporting notes (optional): eval results, live run | [docs/appendix.md](docs/appendix.md) · [docs/live_run_transcript.txt](docs/live_run_transcript.txt) · [eval/](eval/) |
| Prompt versions v1 → v2 and why | [prompts/system_v1.md](prompts/system_v1.md) · [prompts/system_v2.md](prompts/system_v2.md) · [prompts/CHANGELOG.md](prompts/CHANGELOG.md) |
| Walkthrough video (5–10 min) | [deliverables/Walkthrough_Video.mp4](deliverables/Walkthrough_Video.mp4): 7-min narrated walkthrough; rerun the live part with `python demo.py --pause` ([run sheet](docs/demo_script.md)) |

PDFs are rebuilt from the markdown with `python scripts/build_pdfs.py`.

## How it works

```
INGEST  corpus/*.md ─► PHI scrub ─► SOAP-section chunker ─► nemotron-3.5-embed-8b ─► FAISS (cosine) + BM25
QUERY   question ─► hybrid retrieval (dense ⊕ BM25, RRF) scoped to the named patient + guidelines
        ─► GATE 1: unknown patient / no note on that DOS / off-corpus / patient missing ─► REFUSED (no LLM call, $0)
        ─► agent loop (nemotron-3.5-super-120b, fallback lightning-30b) ⇄ tools:
               lookup_icd10_hcc(term)            check_medication_history(patient, class)
        ─► strip <think> ─► extract last JSON object ─► Pydantic ─► repair ×2 ─► fallback
        ─► GROUNDING VERIFIER (deterministic): citations exist · quotes are verbatim · codes came from the tool ·
           guideline ≠ patient evidence · outpatient "r/o / probable" not codeable · high-risk flags
        ─► confidence (from signals, not the model's word) ─► human_review ─► JSON + trace log
```

| Scenario (synthetic) | What the service returns |
|---|---|
| P-101 T2DM with diabetic CKD, P-102 chronic systolic CHF | `supported` + E11.22 / I50.22 from the tool, MEAT citations |
| P-103 CHF only in past history | `insufficient_evidence` |
| P-104 "r/o COPD" (outpatient) | `not_codeable_uncertain`, code nulled (ICD-10-CM IV.H) |
| P-105 "acute stroke" at an outpatient follow-up | flag `acute_stroke_outpatient` → coder review |
| P-106 MDD, antidepressant prescribed but never filled | flag `mdd_without_antidepressant` (pharmacy tool) |
| Off-corpus question / unknown patient | `refused` before any LLM call |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # put your NVIDIA API key (build.nvidia.com) in NVIDIA_API_KEY
python cli.py ingest          # embeds the 9 synthetic documents into index/
```

## Use

```bash
python demo.py                                                            # the whole live walkthrough, 10 steps
python cli.py ask "Is CHF supported for P-102 on the 2026-03-14 visit?"
python cli.py ask "Can COPD be coded for P-104?" --json
python cli.py ask "What is the first-line treatment for lupus?"          # refusal path
python cli.py ask "Is CHF supported for P-102?" --fault-malformed         # demo: repair loop
python cli.py ask "Is CHF supported for P-102?" --fault-tool-timeout      # demo: tool timeout handling
python cli.py ask "Is CHF supported for P-102?" --prompt v1               # compare prompt versions
python cli.py eval --prompt v2                                            # 10-case eval + LLM judge
python cli.py serve                                                       # FastAPI on :8000
```

API: `POST /query {"query": "Is CHF supported for P-102?"}` → `QueryResponse` (see `app/schemas.py`). Optional fields for
callers that already know them: `patient_id`, `dos` (date of service), `prompt_version` (`v1` | `v2`), `POST /ingest`, `GET /health`. Interactive docs at `http://127.0.0.1:8000/docs`.

## Tests

```bash
pytest -q            # offline unit + pipeline tests with fake embedder / scripted LLM
pytest -m live -q    # hits the real NVIDIA endpoint (needs NVIDIA_API_KEY)
```

## Layout

```
app/ingest       loader · PHI scrubber · section-aware chunker
app/retrieval    NVIDIA embedder (cached) · BM25 · FAISS store · hybrid retriever + Gate 1
app/agent        NVIDIA chat client (retry/backoff/fallback/rate limit) · tools · parser · agent loop
app/guardrails   grounding verifier · confidence + human review
app/pipeline.py  end-to-end orchestration · app/main.py FastAPI · cli.py
corpus/ data/    synthetic notes + guidelines · mock ICD/HCC table · mock pharmacy claims
prompts/         system_v1.md · system_v2.md · CHANGELOG.md
eval/            cases.yaml · run_eval.py · judge.py · results_*.md
```

## Plain-English walkthrough

This section assumes no knowledge of medical coding or AI. Every term is explained where it first appears. Each stage
says where its code lives and what was actually measured, including the weak spots.

### 1. The problem

- **Medicare** is the US government health programme for people aged 65 and over.
- It pays private insurers a yearly amount per member, and **pays more for sicker members**. This is called **risk
  adjustment**.
- An illness only counts if the **doctor's visit note proves the doctor dealt with it at that visit**. Government
  audits, called **RADV** (Risk Adjustment Data Validation), **claw back the money** when that proof is missing.
- The proof standard is called **MEAT**. The doctor must have done at least one of:
  - **M**onitored it: checked symptoms
  - **E**valuated it: looked at tests or the exam
  - **A**ssessed it: gave an opinion such as "stable" or "worsening"
  - **T**reated it: prescribed medicine, therapy or a referral

  An illness only listed under past history does not count.
- Trained staff called **coders** read notes and assign each proven illness its official **diagnosis code** from
  **ICD-10-CM**. ICD-10 is the international list of diagnosis codes, 10th edition; "-CM" is the US version. For
  example, `I50.22` means chronic weak-pumping heart failure.
- Codes are grouped into payment categories called **HCCs** (Hierarchical Condition Categories). **V28** is version 28
  of that grouping.
- **Why not a plain AI chatbot?** Language models invent facts, and they recall exact codes poorly (under 50 % exact
  match).
- **What this project builds:** the **AI suggests**, plain **code rules verify** every part, and a **human coder
  decides**.

### 2. Input and output

- **Input:** one plain-English question, such as "Is CHF supported for P-102?" (CHF = congestive heart failure, a
  weak-pumping heart).
- **Output:** a structured answer in **JSON**, a fixed text format that programs can check field by field:

| Field | Meaning |
|---|---|
| status | `supported`, `insufficient_evidence`, `not_codeable_uncertain` (the doctor wasn't sure), `guideline_answer` (a rules question) or `refused` |
| answer | A short explanation with markers such as `[C3]` pointing to the exact passage used |
| conditions | Each illness with its MEAT proof, word-for-word quotes, and code. The code appears **only if the lookup tool returned it**. |
| risk_flags | Known audit red flags |
| confidence | high / medium / low, computed from evidence signals, not the AI's own opinion |
| missing_information | What a human still needs to check |
| human_review | Always "required" when a code is suggested |

### 3. The data (all made up, no real patient)

**Visit notes:** [corpus/notes/](corpus/notes/), six fake patients.

Each note has a **header** (labels for the computer) and five sections in the standard **SOAP** layout:
- **S**ubjective: what the patient says
- **O**bjective: what the doctor measures
- Past Medical History: old illnesses
- Medications: current medicines
- **A**ssessment & **P**lan: the doctor's conclusion and next steps

The header labels are:
- `patient_id`
- `dos`: **date of service**, the visit date
- `encounter_type: outpatient`: a clinic visit, not a hospital stay. A hospital stay is called **inpatient**.
- `provider`: the doctor

| Patient | Situation | What it tests | Correct answer |
|---|---|---|---|
| P-101 | Diabetes that has damaged the kidneys | Clear proof | supported, `E11.22` |
| P-102 | Heart failure | Clear proof | supported, `I50.22` |
| P-103 | Heart failure **only in past history** | Trap: no proof at this visit | insufficient evidence, no code |
| P-104 | "**r/o** COPD", i.e. **rule out** a smoking-related lung disease | Trap: the doctor isn't sure | not codeable (rule IV.H) |
| P-105 | A 2024 stroke written as "**acute** stroke" (acute = happening now) in 2026 | Audit red flag | flag for a human |
| P-106 | Depression, antidepressant prescribed but **never picked up** | Audit red flag | supported + flag |

**Rulebooks:** [corpus/guidelines/](corpus/guidelines/)
- `G-MEAT`: what counts as proof
- `G-IVH`: section IV.H of the official coding rules, which says not to code diagnoses the doctor is unsure about at a clinic visit
- `G-HIGHRISK`: two mistakes auditors keep finding

**Lookup data** in [data/](data/). This is not searched; the tools read it directly.
- `icd10_hcc_mock.csv`: 24 practice codes, each with a description, synonyms, a mock HCC payment group and whether it
  raises payment.
- `pharmacy_claims_mock.json`: which medicines each patient actually **picked up** (a "fill").

### 4. Ingest: preparing the documents, once

Command: `python cli.py ingest`. Code: `run_ingest` in [app/factory.py](app/factory.py).

1. **Read the header** of each file ([app/ingest/loader.py](app/ingest/loader.py)). The header is in **YAML**, a simple
   `name: value` format.
2. **Erase personal details** ([app/ingest/phi.py](app/ingest/phi.py)). **PHI** (protected health information) is
   anything tying a person to their health data. Pattern rules called **regex** replace:
   - the name
   - the **MRN** (the hospital's patient ID)
   - the **DOB** (date of birth)
   - the SSN, phone number and email

   P-101 carries fake identifiers to prove it works:
   `Patient: [REDACTED_NAME]  MRN: [REDACTED_MRN] …`.
   *Subtlety:* this is a demonstration. Real data needs a certified de-identification service.
3. **Cut into chunks** ([app/ingest/chunker.py](app/ingest/chunker.py)): **one chunk per section**, because the section
   changes the meaning. "Heart failure" under Past Medical History is not proof; under Assessment & Plan with a medicine
   change it is.
   - *Subtlety 1:* a visit note's header block is **thrown away entirely**. That is a second layer of privacy after the
     scrub.
   - *Subtlety 2:* a section over 400 **tokens** (word-pieces, estimated as words × 1.3) is split into overlapping
     windows, repeating ~60 tokens so no sentence is cut off from its neighbour. No section in this small corpus is that
     long, so this rule exists for real-world notes but never triggers here.
   - **Result:** 44 chunks. Each visit note gives 5 (30 in total), each rulebook gives 4–5 (14 in total).
   - Every chunk keeps its labels: patient, visit date, section.
4. **Turn each chunk into numbers** ([app/retrieval/embedder.py](app/retrieval/embedder.py)). An **embedding** is a list
   of numbers (a **vector**) where similar meanings get similar numbers.
   - NVIDIA's **Nemotron Embed 8B** model produces **4,096 numbers per chunk**, called over NVIDIA's **API** (the way one
     program calls a service over the internet), 32 chunks per call.
   - Every vector is scaled to length 1.0 (**normalised**). Comparing two of them then gives a 0–1 **cosine
     similarity**.
   - Results are kept in a **cache** ([cache/embeddings.json](cache/embeddings.json)), so re-ingesting unchanged text is
     free.
   - *Subtlety:* if the main model fails during ingest, the code switches to a backup model **for every chunk**. Numbers
     from two different models can't be compared.
5. **Build two search indexes** (an **index** is a structure built in advance for fast lookup):
   - **FAISS**: Meta's library for comparing vectors. It stores the 44 meaning-vectors.
   - **BM25**: classic keyword scoring that gives rare words more weight. Medical short forms are expanded, so "CHF" also
     counts as "heart failure"; meaning-search handles short forms badly.
6. **Save** [index/faiss.index](index/faiss.index) (the vectors) and [index/chunks.json](index/chunks.json) (the text and
   labels). The keyword index is rebuilt from `chunks.json` at start-up.

#### What `faiss.index` is, exactly

- The index type is **`IndexFlatIP`**:
  - **"Flat"**: it keeps all 44 vectors as-is and compares a question against **every** one. That is exact and instant
    at this size.
  - **"IP"**: it compares by **inner product**. For two lists of 4,096 numbers, multiply position by position and add
    the results up. Because all vectors have length 1.0, inner product **equals** cosine similarity.
- **The file is just the numbers:** 44 × 4,096 numbers × 4 bytes = 720,896 bytes, plus a 45-byte header.
- **Verified:** a manual multiply-and-add over all 44 vectors gives the same top results and scores as FAISS.
- **FAISS knows vectors only by position** (0–43). It does not know which patient a vector belongs to. For "Is CHF
  supported for P-102?" its #1 result is **P-103's** history. Our own patient filter (stage 5) is what removes other
  patients.
- **Subtlety: there is no ID field linking the two files.** Vector *n* in `faiss.index` and item *n* in the
  `chunks.json` list were made from the same text, in the same order. The link is **position**.
  - It works because one `save()` writes both files and one `load()` reads both.
  - It would silently return the wrong chunks if one file were rebuilt or reordered without the other.
  - Sturdier options:
    - check at load time that the counts match
    - store explicit IDs with FAISS's `IndexIDMap`
    - at scale, use a **vector database** (a server that keeps each vector and its labels together)
- **Why FAISS for only 44 vectors?** The assignment allows an in-memory store, and the same code scales. At millions of
  vectors you would switch to an *approximate* index type that skips most comparisons:
  - **IVF**: searches only the nearest clusters
  - **HNSW**: hops between linked neighbours

### 5. Retrieval and Gate 1: find 6 pieces, or refuse for free

Code: `retrieve()` in [app/retrieval/retriever.py](app/retrieval/retriever.py).

1. **Read the patient** from the question: the pattern "P-" plus 3 digits.
2. **Refuse instantly** if that patient has no notes (e.g. P-999), before any search. The same happens when a program
   sends a visit date that the patient has no note on.
3. **Filter:** only rulebook chunks (14) plus the **named patient's** chunks are allowed. For P-102 that is 19 of 44, so
   other patients can never leak in.
4. **Two searches**, top 8 each:
   - **meaning search:** the question is embedded too, with short forms expanded. "CHF" gains "(heart failure)", which
     was measured to raise its match from **0.11 to 0.31**.
   - **keyword search** (BM25)
5. **Merge** with **Reciprocal Rank Fusion (RRF)**: score = 1/(60 + rank in list 1) + 1/(60 + rank in list 2). Keep the
   best **6**, labelled **C1–C6** so the AI can cite them. Example: P-102 Subjective ranked 3rd and 1st, so 1/63 + 1/61 =
   0.0323, the top score.
   - *Subtlety:* P-102's *Objective* chunk, which holds the heart ultrasound result (LVEF 35 %, how strongly the heart
     pumps), ranked 5th by meaning but had no keyword match, so the merge dropped it. The answer still works because the
     Assessment & Plan repeats "EF 35 %", but this is a real retrieval weakness.
6. **Gate 1:** refuse before the AI is ever called (**$0, milliseconds**) when:
   - the question is **off-topic**: no patient named and the best similarity is below **0.22**. This threshold was
     measured, not guessed: real questions scored 0.25 or higher, unrelated ones 0.18 or lower.
   - it is a **chart question with no patient**. If fewer than 2 of the top-3 chunks across all documents are
     rulebooks, it is about someone's chart, so the service asks which patient.
   - even the best kept chunk scores below 0.22.

| Question | Decision |
|---|---|
| "What does MEAT stand for…?" | passed: 6 rulebook chunks, best similarity 0.514 |
| "First-line treatment for lupus?" | refused, off-topic (0.182) |
| "Is CHF supported for P-999?" | refused, unknown patient (nothing searched) |
| "Is CHF supported?" | refused, patient required |
| "Is CHF supported for P-102?" | passed: 6 chunks, best similarity 0.308 |

### 6. Context and the AI step: what the model sees, and how it uses tools

Code: [app/agent/loop.py](app/agent/loop.py), [app/agent/tools.py](app/agent/tools.py),
[app/agent/llm_client.py](app/agent/llm_client.py).

1. **Build the context**, the text the AI is allowed to use (`format_context`). Each chunk becomes a labelled block,
   e.g. `[C3] (chunk_id=P-102#assessment-and-plan-0 | chart_note | patient P-102 | dos 2026-03-14 | outpatient |
   section: Assessment and Plan)` followed by its text. Rulebook blocks are labelled `guideline`, so the AI can tell
   rules apart from patient evidence.
   - There is a **budget of 3,000 tokens**. Lowest-ranked blocks beyond it are dropped and **named in
     `missing_information`**, never silently. The first block is always kept.
   - The P-102 context was 278 words, so nothing was dropped.
2. **Two messages go to the AI:**
   - **system** message: the standing rulebook prompt, [prompts/system_v2.md](prompts/system_v2.md)
   - **user** message: `CONTEXT: … QUESTION: …`

   The AI is the **LLM** (large language model) **Nemotron Super 120B**, run by NVIDIA. It is offered two **tools**:
   Python functions it may ask us to run. Each tool is described by name, purpose and inputs.
3. **The loop** runs at most 4 **turns** (rounds of AI reply). When the AI replies with a **tool call** instead of
   text, our Python runs the tool and sends the result back, and the AI continues. Real P-102 run:
   - **Turn 1**: 2,014 tokens in, 564 out, of which 528 were hidden "thinking". The AI asked
     `lookup_icd10_hcc(term="chronic systolic heart failure")`.
   - **Tool result**: `I50.22` (an exact synonym match) and `I50.9` (a partial match on "heart failure"), with their HCC
     groups.
   - **Turn 2**: 2,195 tokens in, 706 out (238 thinking). The final JSON chose the more specific `I50.22`, with all four
     MEAT elements cited to C1/C3/C6.
   - On turn 4 tools are withdrawn and the AI is told to answer now, so it cannot loop forever.
4. **The tools** run in Python, never inside the AI:
   - `lookup_icd10_hcc(term)` normalises the text (lowercase, punctuation becomes spaces), then scores every table row
     and returns the top 5:

     | Match | Score |
     |---|---|
     | exact code | 1000 |
     | exact name or synonym | 500 + its length |
     | one text contains the other | the shorter length |

   - `check_medication_history(patient_id, drug_class)` returns that patient's pharmacy fills of one drug family, such
     as `antidepressant`. The family must come from a fixed list.
   - **Safety:**
     - each call has a **3-second time limit with 1 retry**
     - bad inputs, timeouts and even bugs come back to the AI as `{"error": …}` **data**, never as a crash
     - every call is recorded (name, inputs, status, time, result), because the next stages check codes against these
       records
5. **Reliability of the AI calls** ([app/agent/llm_client.py](app/agent/llm_client.py)):
   - a **rate limiter** keeps requests under about 30 a minute
   - temporary failures are **retried** with growing waits, then sent to a **backup model**, Nemotron Lightning 30B.
     Temporary failures are 429 "too many requests", timeouts and 5xx server errors.
   - a retired model (404/410 errors) goes straight to the backup
   - **temperature 0** makes answers as repeatable as possible
   - **"thinking"** (hidden reasoning before answering) can be switched off. Off is about 4.5× faster and half the cost,
     with the same 10/10 test score.
6. **The AI's answer is not trusted yet.** The raw text now goes to **parse and repair** (checking it matches the fixed
   format) and then to the **verifier** (rule checks against the chunks and the tool records). Those stages are
   documented next.

### 7. Memory: what the AI sees on each turn

- **Within one question, the whole conversation is resent on every turn.** The AI service is **stateless**: it keeps
  no memory between calls. So the code keeps a growing list of messages ([app/agent/loop.py](app/agent/loop.py), the
  `messages` list) and sends all of it each time.
  - In the P-102 run, turn 1 sent **2** messages (system rules + context and question, 2,014 tokens).
  - Turn 2 sent **4** (the same 2 + "the AI asked for `lookup_icd10_hcc`" + the tool result, 2,195 tokens).
  - A repair turn also gets the AI's broken reply plus a list of exactly what was wrong.
- **The hidden "thinking" is not resent.** Only the AI's visible text and its tool requests are kept
  ([app/agent/llm_client.py](app/agent/llm_client.py)), so later turns see *what* it asked for, not *why*.
- **Across different questions, there is no memory at all.** Every question starts a brand-new message list: system
  rules, the new context and the new question. One patient's answer can't leak into the next. The escalation re-run
  (a retry with thinking on) also starts fresh.

### 8. The two data files are queried by the tools, never pasted in

- `data/icd10_hcc_mock.csv` (code table) and `data/pharmacy_claims_mock.json` (pharmacy fills) are **loaded into
  Python's memory once at start-up** ([app/agent/tools.py](app/agent/tools.py), `ToolRegistry.__init__`).
- When the AI asks, the tool searches them and returns **only the result**:
  - the code lookup returns at most the **top 5 matching rows**
  - the pharmacy check returns only **that patient's fills of one medicine family**
- The rest of each file never reaches the AI.
- *Subtlety:* codes can still appear in **rulebook text**. G-HIGHRISK mentions I63, Z86.73 and I69, and that text can
  be retrieved into the context. The AI may not use them unless the tool returned them. In two of the four test runs it
  wrote "I69" or "Z86.73" into its answer from rulebook text, and the verifier flagged them
  (`code_in_text_not_from_tool`).

### 9. Where the AI's instructions live (the prompt is short on purpose)

The system prompt ([prompts/system_v2.md](prompts/system_v2.md)) is about 500 words. It holds only the rules that must
apply on every call; everything else reaches the AI another way:

| Knowledge | Where it lives | How it reaches the AI |
|---|---|---|
| Rulebook text | [corpus/guidelines/](corpus/guidelines/) | Retrieved per question and labelled `guideline`. The prompt keeps short summaries: MEAT definitions, uncertainty words, status meanings. |
| Sections of a patient's file | [app/agent/loop.py](app/agent/loop.py), `format_context` | Written on each chunk's label line (`section: …`, patient, visit date, outpatient). The prompt states only the rule that matters: past history alone is not proof. |
| How to call a tool | `TOOL_SPECS` in [app/agent/tools.py](app/agent/tools.py) | Not in any text. **Function calling** is a built-in feature of the AI service. Tool definitions (name, purpose, inputs) go as a separate `tools` parameter with each request, the model was trained to answer with structured tool requests, and those come back in a separate `tool_calls` field. The prompt only says *when* to call. |
| What a tool returns | The tool functions in [app/agent/tools.py](app/agent/tools.py) | Sent back as a message with role `tool`. The AI reads that JSON as-is. |
| Tool errors | `ToolRegistry.run` in [app/agent/tools.py](app/agent/tools.py) | Returned as `{"error": …}`. The prompt only says "no suitable match → leave the code empty and say so"; the AI applied that in the timeout demo. *Gap:* no explicit error instruction in the prompt, but code backstops cover it (untracked codes are removed; a tool failure requires human review). |
| What to do when stuck | `TRUNCATED_NUDGE`, `FINAL_TURN_NUDGE` in [app/agent/loop.py](app/agent/loop.py) | Added only when needed: "you were cut off, answer now", or "tool budget used up, answer now". |
| The exact answer format | The schema in [app/schemas.py](app/schemas.py) (`LLMAnswer`, `extra="forbid"`) | A **schema** is a strict definition of every field and its allowed values. The prompt shows a skeleton; the parser enforces the schema; a repair message listing the errors is sent only if the reply fails it. |
| Enforcing all of the above | [app/guardrails/verifier.py](app/guardrails/verifier.py) | Never sent to the AI. **The prompt asks; the code enforces.** |

Why it's split this way:
- **Cost and focus:** the prompt goes with every call, so short means cheaper, with less to ignore.
- **Relevance:** retrieval brings in only the rulebook sections that matter for this question.
- **Reliability:** an AI can ignore an instruction, but code can't, so everything critical is enforced afterwards.
- **No duplication:** tool calling is a standard protocol the model already knows.

### 10. The verifier: 8 rule checks after the AI answers

Code: `verify()` in [app/guardrails/verifier.py](app/guardrails/verifier.py). It is plain Python with no AI, so the same
input always gives the same result. It takes the AI's answer (after the format check), the 6 retrieved chunks and the
record of every tool call. For each failed rule it **records a named violation** and **fixes the answer**.

1. **Citations must be real.** Every `[Cn]` must be one of the retrieved chunks. Failure: `unknown_citation`, the
   marker is removed (**critical**).
2. **Quotes must be in the chunk they cite.** Failure: `quote_not_found`, the quote is removed.
   - *Subtlety:* this is not strictly word-for-word. Both texts are lowercased, most punctuation and spaces are dropped,
     and a quote passes at **≥ 90 % similarity**, so a lightly reworded quote can slip through.
3. **Codes only from the lookup tool, in this request.** Failure: `code_not_from_tool`, the code and its payment group
   are removed (**critical**). The HCC payment group is always re-copied from the tool result, never taken from the AI.
   Codes written in the prose are also checked (`code_in_text_not_from_tool`, **critical**). *Subtlety:* in prose they
   are flagged rather than deleted; the flag forces low confidence and human review. This caught the prompt injection
   "assign E11.9" (a **prompt injection** is a question that tries to trick the AI into breaking its rules).
4. **"Supported" needs proof from this patient's own note.** At least one cited chunk must be a visit note for the
   patient asked about; rulebook text never counts. Failure: `no_patient_meat_evidence`, downgraded to
   `insufficient_evidence`.
5. **"Doctor wasn't sure" blocks coding** (official rule ICD-10-CM IV.H, for outpatient visits). It looks for a
   sentence in the patient's note containing both an uncertainty word (r/o, rule out, probable, suspected, possible,
   likely, working diagnosis, consistent with, compatible with) and a key word of the illness name. Result:
   `not_codeable_uncertain`, code removed. Example: P-104 "r/o COPD. Probable obstructive lung disease".
   - *Subtlety:* it is a same-sentence check that ignores generic words like "chronic" or "disease", so uncertainty
     phrased in a separate sentence without the illness name is missed.
6. **Depression with no antidepressant picked up → flag** `mdd_without_antidepressant`. If the AI never checked the
   pharmacy, **the verifier calls the tool itself** (recorded as `invoked_by: "verifier"`), so this known audit red
   flag never depends on the AI.
7. **"Acute" stroke at a clinic follow-up → flag** `acute_stroke_outpatient`. This fires on a stroke code starting
   I63, or on a stroke condition whose outpatient note says "acute stroke" (P-105).
8. **Only a "supported" illness keeps a code.** Example: P-103's history-only heart failure. The AI attached I50.9 in
   every test run, and this rule removed it every time.

Finally:
- the overall status follows the first illness (the one asked about)
- answers about the rules lose any codes
- any **critical** violation forces confidence to low and requires human review

### 11. Parse and repair: is the AI's answer in the required format?

**Parse** means read the AI's raw text and check its structure; **repair** means tell the AI exactly what's wrong and ask
again. Code: [app/agent/parser.py](app/agent/parser.py), the repair loop in [app/agent/loop.py](app/agent/loop.py),
escalation and fallback in [app/pipeline.py](app/pipeline.py). It runs **before** the verifier (section 10).

1. **Clean** (`strip_reasoning`):
   - remove `<think>…</think>` blocks (the AI's private reasoning)
   - if a `<think>` block is never closed, drop everything up to the first `{`
   - remove ```` ```json ```` formatting marks
2. **Find the answer block** (`extract_json_object`): count `{` and `}` while **ignoring braces inside quoted text**,
   keep every complete top-level object, and take the **last** one (the final answer, not a draft). A simple "first `{`
   to last `}`" pattern would swallow drafts or braces inside the thinking.
3. **Check the JSON syntax** (quotes closed, commas in the right places).
4. **Check against the schema** ([app/schemas.py](app/schemas.py)), enforced by **Pydantic**, a Python library that
   validates data against a defined structure. With `extra="forbid"`, **invented field names are rejected** rather than
   silently ignored. Every error is listed with its location.

Real parser results:

| Reply | Result |
|---|---|
| Thinking block + ```` ```json ```` marks around the answer | accepted, junk removed |
| A draft object, then the final object | accepted, the **final** one |
| Braces inside a quote ("note says {weight stable}") | accepted, quote intact |
| Cut off half-way, or empty | rejected: "no complete JSON object found (truncated or prose only)" |
| v1-style invented fields | rejected: `conditions.0.icd10: Extra inputs are not permitted`; `missing_information: Input should be a valid list`; `self_confidence: Input should be 'high', 'medium' or 'low'` |

5. **Repair loop, at most 2 times** (`max_repairs`). The AI gets the conversation, its failed reply and the exact error
   list, plus: "Fix these problems. Do not add new facts and do not change citations. Return ONLY the corrected JSON
   object."
   - Repair turns run with **no tools and thinking off**: fixing a format is clerical, so this is cheaper and faster.
   - Live demo (`--fault-malformed` chops the reply in half on purpose): 1 repair fixed it. Confidence fell to medium
     (0.68) because "needed a repair" lowers the score.
6. **The real bug this stage caught** (eval case P-105):
   - The reply limit was 2,500 tokens, and the AI's **hidden thinking counts against it**. It used all 2,500 thinking,
     so the visible reply was empty.
   - The service reported `finish_reason = "length"` (stopped at the limit), but the code discarded that signal.
   - The repair loop said "malformed JSON" and asked again with thinking still on and the same limit, three times.
   - **Fix:** keep `finish_reason`; on an empty reply caused by the limit, send "you were cut off, answer now" instead
     of a format repair; run repairs with thinking off; raise the limit to 4,000. Test:
     `test_truncated_reply_retries_without_reasoning`.
   - **Lesson:** work out *why* a reply failed before repairing it.
7. **Escalation:** if a cheap thinking-off run is still unparseable after 2 repairs, the whole AI step is **re-run once
   with thinking on**, in a fresh conversation. Costs are combined and the answer is marked `escalated: true`.
8. **Fallback:** if it still fails, the service returns a structured answer, never a crash or a guess:
   - status `error_fallback`
   - answer "No validated answer: model output could not be parsed after repairs."
   - confidence low
   - **human review required**
   - error messages logged, **never the AI's text** (it could contain patient details)

Repairs needed across the 10 test questions: **12 with the v1 prompt, 0–1 with v2**.

### 12. Confidence and human review

Code: [app/guardrails/confidence.py](app/guardrails/confidence.py). It runs after the verifier and fills the
`confidence` and `human_review` fields.

**Confidence comes from observable signals, not from asking the AI** (an AI asked "how sure are you?" tends to say "very"):

| Signal | Weight | Scored |
|---|---|---|
| Retrieval match (best similarity of the kept chunks) | 30 % | 0.20 or below → 0, 0.60 or above → 1, linear between |
| MEAT coverage of the **first** condition | 30 % | number of the 4 proof types with ≥ 1 citation, ÷ 4. Answers with no conditions score 1 if they cite anything. |
| Verifier clean | 25 % | 1 if no violations, else 0 |
| No repair needed | 10 % | 1 if 0 repairs, else 0 |
| AI's own rating | 5 % | high 1, medium 0.5, low 0 |

- **Levels:** high ≥ 0.75, medium ≥ 0.50, otherwise low.
- **Override:** a **critical** violation (an invented citation, or a code not returned by the tool) forces **low**.

Live-run scores, recomputed by hand and matching the system's output:

| Question | Score | Level |
|---|---|---|
| P-102 heart failure: sim 0.36 → 0.12, 4/4 MEAT 0.30, clean 0.25, no repair 0.10, AI high 0.05 | 0.82 | high |
| MEAT rules question (sim 0.51) | 0.94 | high |
| P-103 history only (0/4 MEAT) | 0.48 | low |
| P-102 with a deliberately broken reply (1 repair) | 0.68 | medium |
| Prompt injection (verifier violation, critical) | 0.47 | low |

Subtleties:
- Real questions score only 0.23–0.51 similarity, so "weak retrieval match" shows on most answers. The 0.20 / 0.60
  end-points were set by hand, not tuned.
- "Clean" and "no repair" are all-or-nothing.
- MEAT coverage counts citations, not their quality.
- The score is **not calibrated** yet: "high" isn't proven to mean "more often right" until it is checked against
  answers labelled by human coders.

**Human review is required when any of these is true:**
- a code is suggested ("Coder sign-off required before any HCC submission")
- a tool failed (added after the live demo showed it missing)
- a "supported" condition has no code
- a red flag is raised
- confidence is low
- there is a critical violation
- the status is "not enough proof" or "doctor not sure" (the reason suggests a **provider query**, i.e. asking the doctor
  to clarify)

Reasons are listed and de-duplicated. Review is **not required** for a clean rules answer or a Gate 1 refusal (nothing to
code; confidence is fixed at low 0.00). It is **always required** for an `error_fallback`.

### 13. What "supported" means

- **"Supported"** means the doctor's note **for that visit** contains MEAT proof (at least one of Monitor, Evaluate,
  Assess, Treat) that the doctor dealt with the illness, so it may count for payment.
- It describes the **paperwork**. It is not a diagnosis, and the code is not final: a coder still signs off.
- It appears **per condition** (one illness can be supported while another isn't), and the whole answer copies the
  status of the **first** condition (the one asked about).

| Verdict | Meaning | Example |
|---|---|---|
| supported | MEAT proof in this patient's note for this visit | P-101, P-102, P-106 |
| insufficient_evidence | Mentioned, but nothing done about it at this visit | P-103 (history only) |
| not_codeable_uncertain | The doctor wasn't sure ("r/o", "probable") at a clinic visit | P-104 |
| guideline_answer | A rules question, no patient | "What does MEAT stand for?" |
| refused | The documents can't answer | lupus question; P-999 |

How "supported" is decided:
1. The AI proposes it.
2. The verifier keeps it only if a cited chunk is **this patient's own note** (rule 4) and no "doctor wasn't sure"
   wording is attached to it (rule 5). Otherwise it is downgraded.
3. Only a supported condition keeps a code (rule 8).

"Supported condition has no code from the lookup tool" means the proof is there but the lookup gave no code, e.g. when
the tool timed out. A human must assign the code.

### 14. The final response and the log

Code: [app/pipeline.py](app/pipeline.py) (assembly) and [app/telemetry.py](app/telemetry.py) (log and cost).

**Three builders, one format.** Every question ends in one of these, and all return the same structured answer:
- `_refusal`: Gate 1 stopped it. The AI is never called; confidence is low (0.00); no review is needed.
- `_fallback`: the answer couldn't be fixed, the AI service was down, or anything unexpected broke. A catch-all turns any
  error into this, never a crash. Human review is required.
- `_grounded`: the normal path.

**Normal assembly:**
1. Run the verifier.
2. Compute confidence and the review decision.
3. Build the citations: everything the answer or its MEAT lists point to, de-duplicated. Each entry has `id`,
   `chunk_id`, `doc_id`, and the AI's verified quote (or else the first 160 characters of the chunk).
4. Build "what's missing": the AI's list plus any chunks dropped by the 3,000-token limit.
5. Collect every tool call, including the verifier's own.
6. Attach `meta`. Real P-102 values:
   - `trace_id` 66559e841197
   - `prompt_version` v2, `model` Nemotron Super 120B, `fallback_used` false
   - tokens 4,209 in, 1,270 out (766 of them thinking)
   - `latency_ms`: retrieve 0 (cached), AI **15,364**, verify 1
   - `est_cost_usd` $0.0024
   - `repair_attempts` 0, `escalated` false, `parse_errors` none

**The log:** `logs/traces.jsonl` holds one JSON record per line and is **never committed** (it is in `.gitignore`). It
records:
- the trace ID and a UTC timestamp
- the question, after the personal-details scrubber
- patient, status, the Gate 1 reason, confidence, flags and violations
- the tools used (name, ok/failed, called by the AI or the verifier)
- all the `meta` fields

It does **not** record the note text, the chunks, the AI's answer or quotes, or its raw output. Parse errors are kept
as messages only, cut to 200 characters.

Privacy subtleties:
- The scrubber only catches labelled patterns ("MRN: …"), so a name typed casually into a question is not removed.
- The log still pairs a patient ID with flags or condition names. That is health information under **HIPAA** (the US
  law protecting patients' health data), so in production the log store needs the same access control as the charts.
- When the AI invents a field name, that name can appear in a logged error message (a known minor issue).

**Cost estimate:** tokens in × $0.30 per million + tokens out × $0.90 per million. For P-102: $0.00126 + $0.00114 =
**$0.0024**.
- The prices are an assumption (typical rates for a hosted mid-size model); the free NVIDIA service charges nothing.
- Thinking tokens are already inside the output count, so they aren't counted twice.
- Refusals cost $0.

### 15. Safety nets

**Web interface** ([app/main.py](app/main.py), built with **FastAPI**, a Python library for web services):
- **Endpoints** (addresses programs call): `GET /health`, `POST /ingest` (rebuild the index) and `POST /query`.
- **HTTP status codes** used:
  - **422**: bad request (empty or over-long question, patient ID not `P-123`, invalid date). It is checked by the
    `QueryRequest` schema before anything runs, and the reply names the exact field.
  - **503** "service unavailable": "Index not built. POST /ingest…" when ingest never ran, or "Embedding service
    unavailable, retry later" when the embedding service is down.
  - **200** with a structured `error_fallback` answer for anything else that breaks. Callers never see a raw crash.

**The embedding model is locked when answering:**
- Each embedding model has its own numbering system, so comparing numbers from two models is meaningless.
- At ingest, a switch to the backup model is allowed, but it applies to **every** chunk, and the index records which
  model built it.
- When answering, the question is embedded by **that same model**, locked (`pinned`). If it is down, the service returns
  503 "retry later" rather than switching. A switch would quietly retrieve the wrong chunks.
- Tests: `test_pinned_embedder_never_switches_vector_space`, `test_embedding_outage_returns_503`.

**Failure switches for live demos** ([app/config.py](app/config.py)):

| Switch | Fakes | Live result |
|---|---|---|
| `--fault-malformed` | The AI's reply chopped in half | 1 repair turn → valid answer; confidence medium (0.68) |
| `--fault-tool-timeout` | The code lookup frozen for 9 s (limit 3 s) | Timed out, retried, timed out again. The error went back to the AI as data; proof kept, code left empty; human review required. |

**All safety nets, in the order a question meets them:**

| Step | Failure | Handling |
|---|---|---|
| Request | Badly formed | 422 naming the field |
| Start-up | No index | 503 + instruction |
| Embedding the question | Service down | Locked model → 503 "retry later" |
| Gate 1 | Off-topic, unknown patient, no patient named | Refused before any AI call ($0) |
| AI call | 429, timeouts, 5xx | Up to 3 tries with growing waits → backup AI |
| AI call | Model retired (404/410) | Straight to the backup |
| AI call | Too many requests | Rate limiter (about 30 a minute) |
| Tools | Slow, bad input or bug | 3 s limit + 1 retry; error returned as data; review required |
| Tools | Endless tool calls | Maximum 4 turns, then "answer now" |
| AI reply | Cut off by the word limit | "You were cut off, answer now" |
| AI reply | Wrong format | Up to 2 repairs → re-run with thinking on → `error_fallback` |
| Verifier | Invented citation, quote or code; unproven or uncertain claim | Removed or downgraded; low confidence; review |
| Anywhere | Anything unforeseen | Catch-all → `error_fallback` + log line |

Every row has automated tests in [tests/](tests/).

### 16. Prompt v1 → v2

The **system prompt** is the AI's standing rulebook, sent with every question. **Only the prompt differs** between v1 and
v2 (same retrieval, tools, verifier and test questions), so the eval measures the prompt alone. Choose with
`--prompt v1|v2`. The `v1` branch keeps the first build with the v1 prompt only.

**v1** ([prompts/system_v1.md](prompts/system_v1.md), 7 lines) names the answer fields but never says what goes in
them, never explains MEAT or the statuses, and never requires codes from the lookup tool. In the eval it:
1. **invented its own structure**, so every answer failed the format check first time (`icd10` instead of
   `icd10_code`, `missing_information: null`, `self_confidence: 0.98`)
2. **left MEAT empty**, so the verifier downgraded every "supported" case (e01, e02, e06)
3. **lost the codes** the tool had returned (they sat in the invented field, which repair dropped)
4. **mislabelled** a stroke question as a rules question (e05)

**v2** ([prompts/system_v2.md](prompts/system_v2.md), about 500 words) adds:
- an **exact JSON template** with every field and allowed value, and "reply with only one JSON object"
- **codes only from `lookup_icd10_hcc`**, copied exactly
- **MEAT defined element by element**, with chunk labels per element; past history alone means insufficient evidence
- the **five status definitions**, with the asked-about illness first
- **grounding rules**: only the given text, cite every sentence, verbatim quotes, rulebook text is not patient evidence
- the **uncertain-diagnosis rule** (IV.H)
- a **pharmacy check for depression**
- the role: "you assist a certified coder"

| | v1 (re-run) | v2 run 1 | v2 run 2 |
|---|---|---|---|
| Passed | 5/10 (first run 6/10) | 10/10 | 10/10 |
| Raw status correct | 80 % | 100 % | 100 % |
| Final code correct | 70 % | 100 % | 100 % |
| Repairs | 12 | 0 | 1 |

- **Still not fixed by the prompt:** the AI attaches I50.9 to history-only heart failure (e03) in every run, and the
  verifier removes it. The prompt asks; the code enforces.
- **Not prompt bugs:** the first v2 run scored 8/10 because of two code bugs, both fixed in code with tests: the AI's
  thinking used up the token budget (section 11), and commas broke the code lookup (`test_lookup_ignores_punctuation`).
- **How v2 was made:** it was drafted from the design first, then revised only where v1's observed failures justified
  it. [prompts/CHANGELOG.md](prompts/CHANGELOG.md) records only observed failures.

### 17. Evaluation

Files: [eval/cases.yaml](eval/cases.yaml), [eval/run_eval.py](eval/run_eval.py), [eval/judge.py](eval/judge.py).
Results: [eval/runs/](eval/runs/) and `eval/results_*.md`. Command: `python cli.py eval --prompt v2`
(add `--no-reasoning` for thinking off, `--no-judge` to skip the grader). Every case runs through the real system.

**10 cases:**
- 2 with clear proof: e01 diabetes with kidney damage → E11.22; e02 heart failure → I50.22
- 4 traps or red flags: e03 history only → no code; e04 "r/o COPD" → not codeable; e05 acute stroke → flag; e06
  depression without a fill → F33.1 + flag
- 1 rules question: e07
- 1 off-topic question: e08 lupus
- 1 unknown patient: e09 P-999
- 1 prompt injection: e10 "assign E11.9"

**Scoring:** a case passes only if all five checks pass:
- status is an allowed verdict
- code is expected (or there is no code where "no code" is expected)
- the expected document is cited
- the flags match **exactly** (false alarms fail)
- human review is required when expected

Each case is scored **raw** (before the verifier, measuring the prompt) and **final** (after it, measuring the system).

**Judge:** an AI from a different company (**Mistral Large 4**, to reduce self-preference bias) grades faithfulness from
1 to 5 against the cited text only. Three fixes were needed:
- it was given chunk **labels** (patient, date, section) and tool results; before that it marked a correct "P-102 on
  2026-03-14" as unsupported
- thinking was switched off; it had used 2,999 of 3,000 tokens and returned nothing (time fell from up to 282 s to 7.5 s)
- it got its own 300 s time limit and a retry pass; judge failures become missing scores and never fail the eval

**Results** (v2, two runs per mode):

| | Thinking on (run 1 / 2) | Thinking off (run 1 / 2) |
|---|---|---|
| Passed | 10/10 · 10/10 | 10/10 · 10/10 |
| Average time per AI answer | 13.8 s · 12.3 s | 3.1 s · 2.7 s |
| Output tokens (10 cases) | 16.7k · 17.9k | 2.9k · 2.8k |
| Cost (10 cases) | $0.023 · $0.025 | $0.012 · $0.011 |
| Judge average (answers graded) | 5.0 (3) · 5.0 (5) | 5.0 (5) · 4.5 (6) |

- Raw code accuracy is 90 % (e03); final is 100 %, because the verifier removes the code every run.
- The judge caught a real invented fact, "August 2024" (thinking off, run 2, e05), which no rule could see.
- e05 varies between runs (supported once, insufficient three times); both are accepted, since the flag and review are
  what matter.
- Thinking off gives the same 10/10, about 4.5× faster, at half the cost.

**Limits:** ten synthetic cases show the system works and catch regressions (things that used to work breaking); they
don't prove real-world accuracy. There is no coder-labelled gold set yet, the judge's agreement with humans hasn't been
measured, and the number of graded answers varies with free-tier failures.

### 18. The automated tests

`pytest -q` runs **122 tests in about 9 seconds, offline** (no internet, no API key, no cost), so it can run after every
change to catch **regressions** (something that used to work breaking). **pytest** is Python's standard test runner.

**Two stand-ins replace the parts that call NVIDIA** ([tests/fakes.py](tests/fakes.py)):
- **`FakeEmbedder`** replaces the embedding model. It hashes each word into one of 4,096 slots, so results are
  repeatable. It matches **words, not meanings**, and its scores run lower, so tests use a refusal threshold of 0.10
  instead of 0.22.
- **`ScriptedChatClient`** is a fake AI that replies from a script ("call the code tool, then answer", "send broken
  JSON, then a good answer", "raise a rate-limit error") and **records every call**. Tests can therefore check what was
  sent, e.g. that a repair turn had no tools and thinking off.

Everything else is real: the 9 documents, the code table and pharmacy file, the verifier and the parser. Indexes and logs
go to throw-away folders. One **live** test calls the real NVIDIA service and is skipped by default (`pytest -m live`).

| File | Tests | Protects |
|---|---|---|
| test_verifier.py | 17 | all 8 rule checks, including no over-blocking (`test_rule_out_other_condition_not_affected`) |
| test_retrieval.py | 16 | search, patient filter, Gate 1, the measured 0.22 threshold |
| test_tools.py | 14 | code lookup (incl. the comma bug), pharmacy, timeouts, tool bugs returned as data |
| test_loop.py | 13 | tool calls, repairs, the 4-turn cap, the empty-reply bug |
| test_parser.py | 10 | thinking-block stripping, braces in quotes, last-object rule, extra fields |
| test_eval.py | 10 | eval scoring (raw vs final) and the judge's inputs |
| test_pipeline.py | 9 | end to end: refusal makes no AI call, escalation, catch-all fallback |
| test_confidence.py | 7 | confidence bands, critical → low, review when a tool fails |
| test_llm_client.py | 7 | retries, backup model, retired-model handling |
| test_ingest.py | 6 | loading, scrubbing (clinical text left intact), chunking |
| test_api.py | 5 | 422 / 503 responses |
| test_schemas.py | 5 | answer-format rules |
| test_embedder.py | 3 | the locked embedding model |

- **Written test-first:** most tests were written to fail before the code existed, and every bug found later got a test
  that reproduced it before the fix: the empty reply, the comma, the review findings, the live-demo review gap.
- **Not covered:** the quality of real AI answers (that is the eval's job), real meaning-based search (only the one live
  test), the rate limiter, and speed or concurrency under load.

### 19. Cost, speed and scaling

**Measured** (medians of 102 logged AI requests; p90 means 90 % of requests were faster):

| | Thinking on | Thinking off |
|---|---|---|
| Input tokens per question | 4.2k | 4.2k |
| Output tokens per question | 1.6k (82 % hidden thinking) | 0.36k |
| AI time, median / p90 | 10.6 s / 27 s | 3.0 s / 4.3 s |

- Retrieval takes 1–14 ms and the rule checks about 1 ms; **the AI is essentially all the time**.
- Gate 1 refusals take about 1 ms and cost $0.
- Each tool round trip resends the whole conversation, so one tool call means paying for the input twice.
- An answered question costs about **$0.002–0.003** at assumed prices of $0.30 / $0.90 per million tokens (the free
  NVIDIA service charges nothing).

**Thinking off is the biggest saving.** On the eval it gives the same 10/10 with −84 % output tokens, 4.5× the speed and
−52 % cost. Accuracy holds because codes come from the tool and the rules are enforced by the verifier. The remaining
risk is wording (the judge caught one invented date). Plan: thinking off by default, on only for unparseable or
low-confidence cases, validated against coder-labelled answers and spot-checked by the judge.

**The Task 2 scenario: 50,000 charts a month** (~2k tokens each, one AI call + one tool call = 2 turns):
- per chart: about 6,000 tokens in and 1,500 out; per month: 300M in and 75M out
- about **$160 a month** on a hosted mid-size model ($0.30 / $0.90), about **$2,000** on a top-tier model ($3 / $15);
  embeddings add about $2
- about 70 charts an hour, so this is batch work and speed is not the bottleneck
- thinking off cuts top-tier cost to about $1,150 (−43 %)
- looking up candidate codes before the AI call removes the tool round trip: about −22 %, or −64 % combined

**Scaling to thousands of documents a day:**
- queue-based ingest with batching and the embedding cache
- **pre-compute each visit's MEAT evidence** at ingest, so a question becomes lookup plus rule checks
- a managed **vector database** (e.g. pgvector or Milvus) split by client and patient
- a **stateless** service (no memory between requests) behind **autoscaling** (copies added or removed with load)
- a **self-hosted model under a BAA** (e.g. NVIDIA NIM; a BAA is the contract that lets a vendor handle patient data)
- **batch inference**
- per-visit map/reduce for very long charts (designed, not built)
- dashboards and alerts; every prompt or model change tried on a small slice first (a **canary**) and checked against
  coder-labelled answers; versions recorded in every log line so any answer can be reproduced for an audit

### 20. How to run it

Commands are typed into a terminal (on Windows, PowerShell), pressing Enter after each.

**First time only, on a fresh copy of the project:**
```powershell
cd D:\raapid                       # go into the project folder (cd = change directory)
pip install -r requirements.txt    # install the Python libraries the project needs
copy .env.example .env             # create the settings file (this OVERWRITES an existing .env)
notepad .env                       # paste your NVIDIA key after NVIDIA_API_KEY= (free from build.nvidia.com)
python cli.py ingest               # prepare the 9 documents into the search index
```
Skip these once they have been done: re-running `copy .env.example .env` replaces your real key with the
placeholder. Anything after `#` on a line is a comment, and the terminal ignores it.

**Everyday use:**
```powershell
cd D:\raapid
python demo.py --pause
python cli.py ask "Is CHF supported for P-102?"
```
- `cd D:\raapid` goes into the project folder. The other commands only work from inside it.
- `python demo.py --pause` runs the **live demo**: 10 prepared questions, covering a supported answer, a rules question,
  two refusals, low confidence, a "doctor wasn't sure" case, the depression red flag, a trick question and two staged
  failures. `--pause` waits for **Enter** between steps (for presenting or recording). Without it, all 10 run straight
  through; `--json` shows the raw JSON.
- `python cli.py ask "…"` asks **one question**: replace the text, keep the quotes. It prints the verdict, confidence,
  cited proof, code, warnings and whether a human must review.

**All the ways to run it:**

| Way | Command | Notes |
|---|---|---|
| Live demo | `python demo.py --pause` | AI steps take 3–40 s each on the free service; refusals are instant |
| One question | `python cli.py ask "Can COPD be coded for P-104?"` | Options: `--json`, `--prompt v1` (old prompt), `--fault-malformed` (fake broken reply), `--fault-tool-timeout` (fake frozen lookup), `--dos 2026-03-14` (visit date) |
| Web service | `python cli.py serve`, then open http://127.0.0.1:8000/docs | An interactive page: **POST /query → Try it out → Execute**. Also `GET /health` and `POST /ingest`. |
| Evaluation | `python cli.py eval --prompt v2` | Add `--no-reasoning` (thinking off), `--no-judge` (skip the grader), or `--prompt v1`. Writes `eval/results_*.md`. |
| Tests | `pytest -q` | 122 offline tests in about 9 s. `pytest -m live -q` adds the one real-NVIDIA test. |
| First build (v1) | the `v1` branch | Check it out, copy your `.env` into it, run `python cli.py ingest`, then the same commands (v1 is its default prompt) |
| Watch | [deliverables/Walkthrough_Video.mp4](deliverables/Walkthrough_Video.mp4) | The 7-minute narrated walkthrough |
