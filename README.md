# Hx2Dx-Arena

# Medical Arena — clinical case simulation with images

An LLM **doctor** interviews a simulated **patient**, orders investigations and reads the returned images, then commits to a diagnosis. The cases come from NEJM case reports: one Markdown report plus its figures and tables. Five roles are played by LLMs:

| Role | What it does |
|---|---|
| **script** | Writes the patient's role-play script from the clinical presentation |
| **patient** | Answers the doctor's questions, following the script |
| **data** | Builds the registry of every documented investigation, routes the doctor's `TEST` orders to it (records clerk), reads tables that exist only as images, and extracts the patient's demographics. It runs with reasoning enabled |
| **doctor** | The model under evaluation: asks questions (`ASK:`), orders tests (`TEST:`) and gives a diagnosis (`DIAGNOSIS:`) |
| **examiner** | Extracts the reference diagnosis from the report and grades the doctor's answer |

## Installation

```bash
pip install requests
pip install google-genai          # only for genai: (Vertex AI) models
pip install torch transformers pillow   # only for local: models
```

Keep `clinical_sim_images.py`, `prompts.py` and `run_all.py` in the same folder.

## API keys

```bash
export OPENROUTER_API_KEY=sk-or-...   # models prefixed openrouter: (the default)
export HF_TOKEN=hf_...                # models prefixed hf:
export GOOGLE_CLOUD_PROJECT=my-project   # models prefixed genai: (also run: gcloud auth application-default login)
export GOOGLE_CLOUD_LOCATION=global
```

## Case folder layout

Each case is one folder that contains the Markdown report and its images:

```
cases/
└── case_001/
    ├── case_report.md
    ├── Figure 1.jpg
    ├── Figure 2.png
    └── Table 1.jpg
```

- **Report:** every `.md` file in the folder is read. Anything before the `## Differential Diagnosis` or `## Discussion of Management` heading is the presentation the patient may know; everything after it is hidden from the patient. If neither heading is present the script prints a warning, because the patient would see the answer.
- **Images:** `.jpg`, `.jpeg` and `.png`. To be linked to the investigation they show, a file name must start with `Figure N`, `Fig N`, `Table N`, `Image N` or `Panel N`, and that number must be cited in the report (for example "Figure 2" or "Table 1"). An image with any other name is loaded but never served to the doctor.

## Run one case

From the command line:

```bash
python clinical_sim_images.py --case-dir cases/case_001 --max-turns 30
```

From Python or Jupyter:

```python
import json
import clinical_sim_images as sim

sim.set_models(doctor="openrouter:google/gemma-4-31b-it")   # optional; other roles keep their defaults
result = sim.run("cases/case_001", max_turns=30)

with open("cases/case_001/session_result.json", "w") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
```

`run()` returns the full result as a dictionary. The command-line entry point does not write it to JSON; use the snippet above or `run_all.py`.

### Files created in the case folder

The first run of a case writes the following files. Later runs reuse the first three, so all doctor models are evaluated against the same patient, registry and reference diagnosis.

| File | Content |
|---|---|
| `true_diagnosis.json` | Reference diagnosis, with a verbatim evidence quote from the report |
| `findings_registry.json` | Every investigation documented in the report, with verbatim results and linked images |
| `patient_script.md` | The patient's script |
| `session_output.txt` | Transcript, doctor's diagnosis, reference diagnosis and verdict. Overwritten on every run |

To regenerate the first three files, pass `--rebuild-script` (or `rebuild_script=True` in Python).

## Run every case and save the JSON

`run_all.py` runs every subfolder of `--cases-root` that contains a `.md` report:

```bash
python run_all.py --cases-root cases --out-dir results --max-turns 30
```

Useful options:

```bash
# choose the models (any role you leave out keeps its default)
python run_all.py --cases-root cases --out-dir results/gemma4 \
    --doctor openrouter:google/gemma-4-31b-it \
    --patient openrouter:google/gemini-3.1-flash-lite

# run 4 cases in parallel
python run_all.py --cases-root cases --out-dir results --workers 4

# only some cases
python run_all.py --cases-root cases --only case_001 case_007

# regenerate scripts, registries and reference diagnoses
python run_all.py --cases-root cases --rebuild-script

# rerun cases that already have a result
python run_all.py --cases-root cases --no-skip
```

Output:

```
results/
├── case_001.json     # full result of each case (also copied to cases/case_001/session_result.json)
├── case_002.json
└── summary.json      # models used, accuracy, and one row per case
```

The batch can be interrupted and restarted: cases that already have a result in `--out-dir` are skipped, and cases that failed are retried. A case that fails, for example because of a malformed report or a model error, is saved with an `error` field and does not stop the batch. Use a separate `--out-dir` for each doctor model so their results do not overwrite each other.

The same thing from Jupyter, without the script:

```python
import json
from pathlib import Path
import clinical_sim_images as sim

out = Path("results"); out.mkdir(exist_ok=True)
for case in sorted(p for p in Path("cases").iterdir() if p.is_dir()):
    try:
        result = sim.run(case, max_turns=30, verbose=False)
    except (Exception, SystemExit) as e:
        result = {"case": str(case), "error": str(e)}
    (out / f"{case.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(case.name, result.get("verdict", result.get("error")))
```

### Result JSON

Main fields of each per-case JSON:

| Field | Meaning |
|---|---|
| `true_diagnosis` / `doctor_diagnosis` | Reference diagnosis and the doctor's diagnosis |
| `verdict`, `correct`, `verdict_explanation` | Examiner's grade |
| `turns_used`, `forced_conclusion` | Turns spent; `true` if the doctor ran out of turns |
| `transcript` | The full dialogue, test results and image readings |
| `doctor_reasoning`, `doctor_reasoning_tokens` | The doctor's reasoning for each turn, if the model returns it |
| `models`, `openrouter_reasoning`, `genai_thinking_budget`, `data_reasoning` | Configuration used, for reproducibility |
| `elapsed_s` | Seconds spent on the case (added by `run_all.py`) |

## Models

A model is written as `provider:model-id`:

| Prefix | Backend | Example |
|---|---|---|
| `openrouter:` | OpenRouter (default if no prefix is given) | `openrouter:google/gemma-4-31b-it` |
| `hf:` | Hugging Face inference router | `hf:<org>/<model>` |
| `genai:` | Google Vertex AI | `genai:gemini-3.5-flash-lite` |
| `local:` | transformers on your own GPU or Mac | `local:google/medgemma-4b-it` |

The doctor and the data models must accept images: the doctor reads the radiology and pathology figures, and the data model reads tables that exist only as images. If the doctor's model rejects an image, it receives the text report of the study instead.

## Configuration

Set these as module variables before calling `run()`:

```python
sim.MAX_TURNS = 30                                  # default number of turns
sim.DATA_REASONING = False                          # turn off reasoning for the data agent
sim.DATA_OPENROUTER_REASONING = {"effort": "high"}  # reasoning effort on OpenRouter / HF
sim.DATA_THINKING_BUDGET = 8192                     # thinking budget on Vertex AI
sim.set_openrouter_reasoning("openrouter:google/gemma-4-31b-it", {"enabled": False})   # per-model reasoning
sim.set_genai(project="my-project", location="global", thinking_budget=0)               # Vertex AI settings
```

All prompts are in `prompts.py`.
