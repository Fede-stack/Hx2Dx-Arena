#simulazione di casi clinici: dottore, paziente, clerk degli esami, giudice
#prompt in prompts.py; modelli con prefisso openrouter: hf: genai: local:

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path

import requests

import prompts as P

PROVIDERS = {
    "openrouter": {"url": "https://openrouter.ai/api/v1/chat/completions",
                   "env": "OPENROUTER_API_KEY"},
    "hf": {"url": "https://router.huggingface.co/v1/chat/completions",
           "env": "HF_TOKEN"},
}
LOCAL_PROVIDER = "local"
GENAI_PROVIDER = "genai"
DEFAULT_PROVIDER = "openrouter"

API_KEYS = {name: os.environ.get(cfg["env"], "") for name, cfg in PROVIDERS.items()}

GENAI_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "glossy-depot-480808-m8")
GENAI_LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
GENAI_THINKING_BUDGET = 0  #0 = thinking spento, None = default del modello
EMPTY_RETRY_TEMPERATURE = 0.3  #solo per ritentare una risposta vuota
_GENAI_CLIENT = None

LOCAL_DTYPE = "bfloat16"
LOCAL_DEVICE_MAP = "cuda:0"  #"auto" = più gpu, "mps" = mac
LOCAL_LOAD_IN_4BIT = False  #richiede bitsandbytes
LOCAL_MAX_NEW_TOKENS = 1024
_LOCAL_MODELS = {}

PATIENT_MODEL = "openrouter:google/gemini-3.1-flash-lite"
DOCTOR_MODEL = "openrouter:google/gemma-4-31b-it"
DATA_MODEL = "openrouter:google/gemma-4-31b-it"
EXAMINER_MODEL = "openrouter:google/gemini-3.1-flash-lite"
SCRIPT_MODEL = "openrouter:google/gemini-3.1-flash-lite"

SCRIPT_FILENAME = "patient_script.md"
REGISTRY_FILENAME = "findings_registry.json"
DIAGNOSIS_FILENAME = "true_diagnosis.json"

MAX_TURNS = 50
PATIENT_WORD_CAP = 50  #taglio duro delle risposte del paziente
REQUEST_DELAY = 1.0  #pausa tra chiamate e base del backoff
TIMEOUT = 90
MAX_TOKENS = 8000
REGISTRY_CHUNK_CHARS = 7000
DIAGNOSIS_CONTEXT_CHARS = 60000
GENAI_SEED = 0

#ragionamento solo per l'agente data (registro, clerk, tabelle, dati anagrafici)
DATA_REASONING = True
DATA_OPENROUTER_REASONING = {"effort": "medium"}  #openrouter e hf
DATA_THINKING_BUDGET = 4096  #vertex
DATA_MAX_TOKENS = 16000  #comprende il ragionamento

#per modello (id senza prefisso): oggetto "provider" di openrouter
OPENROUTER_ROUTING = {
}

#per modello: oggetto "reasoning" di openrouter
OPENROUTER_REASONING = {
}


#ragionamento dell'ultima chiamata, per thread
_CALL_INFO = threading.local()


def _record_call(reasoning=None, reasoning_type=None, reasoning_tokens=None):
    _CALL_INFO.data = {"reasoning": reasoning or None, "reasoning_type": reasoning_type,
                       "reasoning_tokens": reasoning_tokens}


def last_call_info():
    return dict(getattr(_CALL_INFO, "data", None) or
                {"reasoning": None, "reasoning_type": None, "reasoning_tokens": None})


def split_model(spec):
    provider, sep, model = spec.partition(":")
    if not sep or (provider not in PROVIDERS
                   and provider not in (LOCAL_PROVIDER, GENAI_PROVIDER)):
        return DEFAULT_PROVIDER, spec
    return provider, model


def set_models(patient=None, doctor=None, data=None, examiner=None, script=None):
    global PATIENT_MODEL, DOCTOR_MODEL, DATA_MODEL, EXAMINER_MODEL, SCRIPT_MODEL
    PATIENT_MODEL = patient or PATIENT_MODEL
    DOCTOR_MODEL = doctor or DOCTOR_MODEL
    DATA_MODEL = data or DATA_MODEL
    EXAMINER_MODEL = examiner or EXAMINER_MODEL
    SCRIPT_MODEL = script or SCRIPT_MODEL
    chosen = {"patient": PATIENT_MODEL, "doctor": DOCTOR_MODEL, "data": DATA_MODEL,
              "examiner": EXAMINER_MODEL, "script": SCRIPT_MODEL}
    for role, spec in chosen.items():
        provider, model = split_model(spec)
        if provider in (LOCAL_PROVIDER, GENAI_PROVIDER):
            continue
        if not API_KEYS.get(provider):
            print(f"WARNING: no API key set for '{provider}' (needed by the {role} model). "
                  f"Export {PROVIDERS[provider]['env']} or call set_api_key(..., '{provider}').")
    return chosen


def set_api_key(key, provider=DEFAULT_PROVIDER):
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {list(PROVIDERS)}")
    API_KEYS[provider] = key


def set_openrouter_provider(model, routing):
    model_id = split_model(model)[1]
    if routing is None:
        OPENROUTER_ROUTING.pop(model_id, None)
    else:
        OPENROUTER_ROUTING[model_id] = routing


def set_openrouter_reasoning(model, reasoning):
    model_id = split_model(model)[1]
    if reasoning is None:
        OPENROUTER_REASONING.pop(model_id, None)
    else:
        OPENROUTER_REASONING[model_id] = reasoning


def set_genai(project=None, location=None, thinking_budget="unchanged"):
    global GENAI_PROJECT, GENAI_LOCATION, GENAI_THINKING_BUDGET, _GENAI_CLIENT
    GENAI_PROJECT = project or GENAI_PROJECT
    GENAI_LOCATION = location or GENAI_LOCATION
    if thinking_budget != "unchanged":
        GENAI_THINKING_BUDGET = thinking_budget
    _GENAI_CLIENT = None


def load_local(model_id):
    if model_id in _LOCAL_MODELS:
        return _LOCAL_MODELS[model_id]

    import torch
    from transformers import AutoConfig, AutoTokenizer

    print(f"[local] loading {model_id} ...", flush=True)
    kwargs = {"device_map": LOCAL_DEVICE_MAP,
              "dtype": getattr(torch, LOCAL_DTYPE) if LOCAL_DTYPE != "auto" else "auto"}
    if LOCAL_LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        kwargs.pop("dtype", None)

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    is_multimodal = hasattr(cfg, "vision_config") or "vision" in str(getattr(cfg, "architectures", "")).lower()

    if is_multimodal:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(model_id, trust_remote_code=True, **kwargs)
    else:
        from transformers import AutoModelForCausalLM
        proc = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, **kwargs)

    model.eval()
    if proc.__class__.__name__.endswith("Tokenizer") or hasattr(proc, "pad_token"):
        tok = proc if hasattr(proc, "pad_token") else getattr(proc, "tokenizer", None)
        if tok is not None and tok.pad_token is None:
            tok.pad_token = tok.eos_token

    print(f"[local] {model_id} ready ({'multimodal' if is_multimodal else 'text-only'})")
    _LOCAL_MODELS[model_id] = (model, proc, is_multimodal)
    return _LOCAL_MODELS[model_id]


def unload_local(model_id=None):
    import gc
    import torch
    for key in ([model_id] if model_id else list(_LOCAL_MODELS)):
        _LOCAL_MODELS.pop(key, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_local_messages(messages, is_multimodal):
    from io import BytesIO

    out, images = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": content}]}
                       if is_multimodal else {"role": m["role"], "content": content})
            continue

        parts, texts = [], []
        for part in content or []:
            if part.get("type") == "text":
                parts.append({"type": "text", "text": part["text"]})
                texts.append(part["text"])
            elif part.get("type") == "image_url" and is_multimodal:
                from PIL import Image
                url = part["image_url"]["url"]
                if url.startswith("data:"):
                    raw = base64.b64decode(url.split(",", 1)[1])
                    img = Image.open(BytesIO(raw)).convert("RGB")
                    images.append(img)
                    parts.append({"type": "image"})
        out.append({"role": m["role"], "content": parts if is_multimodal else "\n".join(texts)})
    return out, images


def local_chat(model_id, messages, temperature=0.0, max_tokens=None):
    import torch

    model, proc, is_multimodal = load_local(model_id)
    conv, images = _to_local_messages(messages, is_multimodal)

    if is_multimodal:
        inputs = proc.apply_chat_template(
            conv, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
            **({"images": images} if images else {}),
        )
    else:
        text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = proc(text, return_tensors="pt")

    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[-1]

    gen = {"max_new_tokens": max_tokens or LOCAL_MAX_NEW_TOKENS, "do_sample": temperature > 0}
    if temperature > 0:
        gen["temperature"] = temperature

    with torch.inference_mode():
        out = model.generate(**inputs, **gen)

    tok = proc if hasattr(proc, "decode") else proc.tokenizer
    return tok.decode(out[0][prompt_len:], skip_special_tokens=True).strip()


def _genai_client():
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        from google import genai
        from google.genai import types
        _GENAI_CLIENT = genai.Client(
            vertexai=True, project=GENAI_PROJECT, location=GENAI_LOCATION,
            http_options=types.HttpOptions(timeout=TIMEOUT * 1000),
        )
    return _GENAI_CLIENT


def _to_genai(messages):
    from google.genai import types

    system, contents = [], []
    for m in messages:
        content = m.get("content")
        items = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])

        if m["role"] == "system":
            system += [p["text"] for p in items if p.get("type") == "text" and p.get("text")]
            continue

        parts = []
        for p in items:
            if p.get("type") == "text" and p.get("text"):
                parts.append(types.Part.from_text(text=p["text"]))
            elif p.get("type") == "image_url":
                url = p["image_url"]["url"]
                if url.startswith("data:"):
                    header, b64 = url.split(",", 1)
                    mime = header[5:].split(";")[0] or "image/jpeg"
                    parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        if not parts:
            continue

        role = "model" if m["role"] == "assistant" else "user"
        if contents and contents[-1].role == role:
            contents[-1].parts.extend(parts)
        else:
            contents.append(types.Content(role=role, parts=parts))

    #vertex rifiuta una storia che finisce con un turno del modello
    if contents and contents[-1].role == "model":
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=P.GENAI_CONTINUE)]))

    return ("\n\n".join(system) or None), contents


def genai_chat(model_id, messages, temperature=0.0, max_tokens=None, max_retries=4, fatal=True,
               thinking_budget=None):
    from google.auth.exceptions import DefaultCredentialsError
    from google.genai import errors, types

    system, contents = _to_genai(messages)
    cfg = {"temperature": temperature, "max_output_tokens": max_tokens or MAX_TOKENS,  "seed": GENAI_SEED,
           "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)}
    if system:
        cfg["system_instruction"] = system
    budget = GENAI_THINKING_BUDGET if thinking_budget is None else thinking_budget
    if budget is not None:
        cfg["thinking_config"] = types.ThinkingConfig(
            thinking_budget=budget, include_thoughts=budget != 0)
    config = types.GenerateContentConfig(**cfg)

    delay = REQUEST_DELAY
    nudged = False
    for attempt in range(max_retries):
        try:
            resp = _genai_client().models.generate_content(
                model=model_id, contents=contents, config=config)
        except DefaultCredentialsError as e:
            sys.exit(f"No Google Cloud credentials for Vertex AI ({e}). "
                     "Run: gcloud auth application-default login")
        except errors.APIError as e:
            if e.code in (429, 500, 502, 503, 504):
                print(f"    [genai {e.code} for {model_id}: {str(e)[:300]}]")
                print(f"    [retrying in {delay:.0f}s — attempt {attempt + 1}/{max_retries}]")
                time.sleep(delay)
                delay *= 2
                continue
            if not fatal:
                print(f"    [genai {e.code}: {str(e)[:200]}]")
                return None
            sys.exit(f"genai error {e.code} for {model_id}: {str(e)[:800]}")
        except Exception as e:
            print(f"    [genai network error: {type(e).__name__}: {e}; retrying in {delay:.0f}s]")
            time.sleep(delay)
            delay *= 2
            continue

        time.sleep(REQUEST_DELAY)
        parts = (resp.candidates and resp.candidates[0].content
                 and resp.candidates[0].content.parts) or []
        if parts:
            text = "".join(p.text for p in parts
                           if p.text and not getattr(p, "thought", False)).strip()
            thoughts = "\n".join(p.text for p in parts
                                 if p.text and getattr(p, "thought", False)).strip()
        else:
            text, thoughts = (resp.text or "").strip(), ""
        if text:
            usage = getattr(resp, "usage_metadata", None)
            _record_call(thoughts, "summary" if thoughts else None,
                         getattr(usage, "thoughts_token_count", None))
            return text
        if resp.candidates:
            reason = resp.candidates[0].finish_reason
            content = resp.candidates[0].content
            kinds = [("thought" if getattr(p, "thought", False) else
                      "text" if p.text else "other") for p in ((content and content.parts) or [])]
        else:
            reason = getattr(resp.prompt_feedback, "block_reason", None)
            kinds = []
        print(f"    [empty response from {model_id} (reason={reason}, parts={kinds or 'none'}); "
              f"retrying with a nudge — attempt {attempt + 1}/{max_retries}]")

        #ritenta con sollecito e temperatura più alta
        if not nudged and contents and contents[-1].role == "user":
            last = contents[-1]
            contents = contents[:-1] + [types.Content(
                role="user",
                parts=list(last.parts) + [types.Part.from_text(text=P.EMPTY_REPLY_NUDGE)])]
            nudged = True
        cfg["temperature"] = max(temperature, EMPTY_RETRY_TEMPERATURE)
        config = types.GenerateContentConfig(**cfg)
        delay *= 2

    if not fatal:
        return None
    sys.exit(f"Giving up on {model_id} after repeated errors or empty replies from Vertex AI.")


def extract_text(payload):
    choices = payload.get("choices") or []
    if not choices:
        return "", payload.get("error", {}).get("message", "no choices returned")
    message = choices[0].get("message") or {}
    content = message.get("content")

    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    #il ragionamento non diventa mai la risposta: un content vuoto si ritenta
    return (content or "").strip(), choices[0].get("finish_reason", "")


def extract_reasoning(payload):
    message = ((payload.get("choices") or [{}])[0].get("message") or {})
    details = message.get("reasoning_details") or []
    kinds = {str(d.get("type", "")).split(".")[-1] for d in details if isinstance(d, dict)}
    text = message.get("reasoning") or message.get("reasoning_content") or ""
    if not text:
        text = "\n".join(d.get("text") or d.get("summary") or "" for d in details
                         if isinstance(d, dict)).strip()
    kind = ("text" if "text" in kinds else "summary" if "summary" in kinds
            else "encrypted" if "encrypted" in kinds else "text" if text else None)
    usage = payload.get("usage") or {}
    tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return text.strip(), kind, tokens


def chat(model, messages, temperature=0.0, max_retries=4, fatal=True, max_tokens=None,
         reasoning=None, thinking_budget=None):
    #reasoning / thinking_budget: per chiamata, prevalgono sulle impostazioni per modello
    provider, model_id = split_model(model)
    _record_call()

    if provider == GENAI_PROVIDER:
        return genai_chat(model_id, messages, temperature, max_tokens, max_retries, fatal,
                          thinking_budget)

    if provider == LOCAL_PROVIDER:
        for attempt in range(max_retries):
            try:
                text = local_chat(model_id, messages, temperature, max_tokens)
            except Exception as e:
                if not fatal:
                    print(f"    [local error on {model_id}: {type(e).__name__}: {e}]")
                    return None
                raise
            if text:
                return text
            print(f"    [empty local reply from {model_id}; retry {attempt + 1}/{max_retries}]")
        return None if not fatal else sys.exit(f"{model_id} kept returning nothing.")

    url = PROVIDERS[provider]["url"]
    key = API_KEYS.get(provider, "")
    if not key:
        sys.exit(f"No API key for provider '{provider}'. Export "
                 f"{PROVIDERS[provider]['env']}, or call set_api_key(<key>, '{provider}').")

    body = {"model": model_id, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens or MAX_TOKENS, "seed" : 0}
    if provider == "openrouter" and model_id in OPENROUTER_ROUTING:
        body["provider"] = OPENROUTER_ROUTING[model_id]
    if provider == "openrouter" and model_id in OPENROUTER_REASONING:
        body["reasoning"] = OPENROUTER_REASONING[model_id]
    if reasoning is not None:
        body["reasoning"] = reasoning

    delay = REQUEST_DELAY
    for attempt in range(max_retries):
        try:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json"},
                json=body,
                timeout=TIMEOUT,
            )
        except requests.Timeout:
            print(f"    [timeout after {TIMEOUT}s from {model}; retrying]")
            delay *= 2
            continue
        except requests.RequestException as e:
            print(f"    [network error: {e}; retrying in {delay:.0f}s]")
            time.sleep(delay)
            delay *= 2
            continue

        if r.status_code == 200:
            payload = r.json()
            text, reason = extract_text(payload)
            time.sleep(REQUEST_DELAY)
            if text:
                _record_call(*extract_reasoning(payload))
                return text
            print(f"    [empty response from {model} (finish_reason={reason}); "
                  f"retrying — attempt {attempt + 1}/{max_retries}]")
            delay *= 2
            continue

        if r.status_code in (429, 500, 502, 503, 529):
            wait = float(r.headers.get("Retry-After", delay))
            print(f"    [HTTP {r.status_code} from {provider}: {r.text[:300]}]")
            print(f"    [retrying in {wait:.0f}s — attempt {attempt + 1}/{max_retries}]")
            time.sleep(wait)
            delay *= 2
            continue

        if not fatal:
            print(f"    [{provider} {r.status_code}: {r.text[:200]}]")
            return None
        sys.exit(f"{provider} error {r.status_code} for {model_id}: {r.text[:800]}")

    if not fatal:
        return None
    sys.exit(f"Giving up after repeated rate-limit or server errors from {provider} "
             f"for {model_id}. Check your credits and limits, or raise REQUEST_DELAY.")


def data_chat(messages, **kw):
    if DATA_REASONING:
        kw.setdefault("reasoning", DATA_OPENROUTER_REASONING)
        kw.setdefault("thinking_budget", DATA_THINKING_BUDGET)
        kw.setdefault("max_tokens", DATA_MAX_TOKENS)
    return chat(DATA_MODEL, messages, **kw)


def encode_image(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def strip_fences(raw):
    return re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()


def _words(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return " " + " ".join(re.findall(r"[^\W_]+", text)) + " "


def is_verbatim(quote, text):
    q = _words(quote)
    return bool(q.strip()) and q in _words(text)


class CaseError(RuntimeError):
    pass


#prima della discussione: materiale del paziente; dopo: contesto del giudice
CLINICAL_START = r"\n#+\s*(Differential Diagnosis|Discussion of Management)"


def load_case(case_dir):
    case_dir = Path(case_dir)
    md_files = [f for f in sorted(case_dir.glob("*.md")) if f.name not in (SCRIPT_FILENAME, REGISTRY_FILENAME)]
    if not md_files:
        sys.exit(f"No .md case file found in {case_dir}")

    pre_parts, post_parts, all_parts = [], [], []
    split_found = False
    for f in md_files:
        raw = f.read_text(encoding="utf-8")
        all_parts.append(f"\n\n<!-- source: {f.name} -->\n{raw}")
        m = re.search(CLINICAL_START, raw, flags=re.IGNORECASE)
        if m:
            split_found = True
            pre_parts.append(raw[: m.start()])
            post_parts.append(raw[m.start():])
        else:
            pre_parts.append(raw)

    if not split_found:
        print("WARNING: no 'Differential Diagnosis' / 'Discussion of Management' heading found in "
              f"{[f.name for f in md_files]}. Everything would be exposed to the patient agent. "
              "Fix the markdown, or the simulation is invalid.")

    presentation = "\n\n".join(pre_parts)
    expert_report = "\n\n".join(post_parts) if post_parts else presentation
    full_case = "".join(all_parts)

    images = {p.name: p for p in sorted(case_dir.iterdir())
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    return presentation, expert_report, full_case, images


def parse_json_reply(raw):
    cleaned = strip_fences(raw or "")
    try:
        return json.loads(cleaned)
    except ValueError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def closest_passage(quote, text, max_words=60):
    want = set(_words(quote).split())
    best, best_score = "", 0
    for line in text.splitlines():
        have = set(_words(line).split())
        score = len(want & have)
        if score > best_score:
            best, best_score = line.strip(), score
    return " ".join(best.split()[:max_words])


def extract_true_diagnosis(case_dir, full_case, rebuild=False, say=print, max_attempts=3):
    #la citazione deve comparire testualmente nel record
    path = Path(case_dir) / DIAGNOSIS_FILENAME
    if path.exists() and not rebuild:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("diagnosis"):
            say(f"Using existing diagnosis file: {path}")
            return saved["diagnosis"]

    record = full_case[-DIAGNOSIS_CONTEXT_CHARS:]
    messages = [
        {"role": "system", "content": P.DIAGNOSIS_PROMPT},
        {"role": "user", "content": P.DIAGNOSIS_USER.format(record=record)},
    ]
    manual = (f'Write it by hand in {path} as {{"diagnosis": "...", "evidence": "..."}} '
              "and run again.")
    candidate = None

    for attempt in range(1, max_attempts + 1):
        raw = chat(EXAMINER_MODEL, messages, temperature=0.0)
        try:
            d = parse_json_reply(raw)
            diagnosis = d.get("diagnosis")
            evidence = str(d.get("evidence") or "")
        except (ValueError, AttributeError):
            reason = "reply is not valid JSON"
            feedback = P.DIAGNOSIS_RETRY_JSON
        else:
            if diagnosis is None:
                raise CaseError(f"The model found no definitive diagnosis in the record of "
                                f"{case_dir}. {manual}")
            diagnosis = " ".join(str(diagnosis).split())
            candidate = (diagnosis, evidence)
            if not diagnosis:
                reason = "empty diagnosis"
                feedback = P.DIAGNOSIS_RETRY_EMPTY
            elif is_verbatim(evidence, full_case):
                path.write_text(json.dumps({"diagnosis": diagnosis, "evidence": evidence,
                                            "model": EXAMINER_MODEL}, indent=2, ensure_ascii=False),
                                encoding="utf-8")
                say(f"Established diagnosis: {diagnosis}")
                say(f'  evidence: "{evidence}"  -> saved to {path}')
                return diagnosis
            else:
                hint = closest_passage(evidence, full_case)
                reason = f'evidence not found in the record: "{evidence[:150]}"'
                feedback = P.DIAGNOSIS_RETRY_EVIDENCE.format(hint=hint)

        say(f"  [diagnosis extraction attempt {attempt}/{max_attempts} rejected: {reason}]")
        say(f"    model reply: {' '.join((raw or '').split())[:300]}")
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": feedback}]

    last = (f' Last candidate (NOT verified): "{candidate[0]}", evidence "{candidate[1][:200]}".'
            if candidate else "")
    raise CaseError(f"Could not obtain a verified diagnosis for {case_dir} after {max_attempts} "
                    f"attempts.{last} {manual}")


def build_image_index(text, images):
    index = {}
    for name, path in images.items():
        m = re.match(r"(fig(?:ure)?|table|image|panel)\.?[ _-]?(\d+)", name, flags=re.IGNORECASE)
        if not m:
            continue
        kind = "table" if m.group(1).lower() == "table" else "fig"
        num = m.group(2)
        label = rf"{kind}(?:ure)?\.?\s*{num}(?!\d)" if kind == "fig" else rf"table\.?\s*{num}(?!\d)"
        context = [text[max(0, m.start() - 200): m.end() + 200]
                   for m in re.finditer(label, text, flags=re.IGNORECASE)]
        if context:
            index[path] = " ".join(context).lower()
    return index


def parse_findings(raw):
    cleaned = strip_fences(raw)
    try:
        data = json.loads(cleaned)
        return data["findings"] if isinstance(data, dict) else data
    except (ValueError, KeyError, TypeError):
        pass
    out = []
    for m in re.finditer(r"\{[^{}]*\}", cleaned):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("test"):
            out.append(obj)
    return out


def chunk_text(text, size):
    chunks, current = [], ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) > size:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current.strip():
        chunks.append(current)
    return chunks


def build_registry(case_dir, full_case, image_index, rebuild=False, say=print):
    path = Path(case_dir) / REGISTRY_FILENAME
    if path.exists() and not rebuild:
        say(f"Using existing findings registry: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    inventory = "\n\n".join(f"FILE: {p.name}\nCITED IN: {c[:400]}"
                            for p, c in image_index.items()) or "(no image files)"
    chunks = chunk_text(full_case, REGISTRY_CHUNK_CHARS)
    say(f"Indexing every documented investigation ({len(chunks)} passes, then cached)...")

    merged = {}
    for n, chunk in enumerate(chunks, 1):
        raw = data_chat([
            {"role": "system", "content": P.REGISTRY_PROMPT},
            {"role": "user", "content": P.REGISTRY_USER.format(
                inventory=inventory, n=n, total=len(chunks), chunk=chunk)},
        ], temperature=0.0, fatal=False)
        found = parse_findings(raw) if raw else []
        say(f"  part {n}/{len(chunks)}: {len(found)} entries")
        for entry in found:
            if not (entry.get("test") and entry.get("result")):
                continue
            key = entry["test"].strip().lower()
            if key in merged:
                if entry["result"] not in merged[key]["result"]:
                    merged[key]["result"] += f" | {entry['result']}"
                merged[key]["aliases"] = list({*(merged[key].get("aliases") or []),
                                               *(entry.get("aliases") or [])})
                merged[key]["image"] = merged[key].get("image") or entry.get("image")
            else:
                merged[key] = entry

    findings = list(merged.values())
    if not findings:
        sys.exit("Nothing could be indexed. Re-run, or try a stronger DATA_MODEL.")
    path.write_text(json.dumps({"findings": findings}, indent=2), encoding="utf-8")
    say(f"{len(findings)} investigations indexed -> {path}")
    return {"findings": findings}


def index_registry(registry):
    entries = {f"E{i:03d}": e for i, e in enumerate(registry["findings"], 1)}
    lines = []
    for e_id, e in entries.items():
        aliases = ", ".join(e.get("aliases") or [])
        lines.append(f"[{e_id}] {e['test']}" + (f" (also: {aliases})" if aliases else "")
                     + f"\n    result: {e['result']}")
    return entries, "\n".join(lines)


#il clerk sceglie solo voci esistenti; gli estratti devono essere testuali
def route_order(order, entries, catalog, say=print, max_attempts=3):
    messages = [
        {"role": "system", "content": P.CLERK_PROMPT},
        {"role": "user", "content": P.CLERK_USER.format(catalog=catalog, order=order)},
    ]
    for attempt in range(1, max_attempts + 1):
        raw = data_chat(messages, temperature=0.0)
        problem = None
        try:
            d = json.loads(strip_fences(raw))
            status = str(d.get("status", "")).strip().lower()
            note = str(d.get("note") or "")
        except (ValueError, AttributeError):
            problem = "your reply was not valid JSON"
        else:
            if status in ("not_available", "unclear"):
                return status, [], note
            if status != "found":
                problem = f"'{status}' is not a valid status"
            else:
                picked = []
                for m in d.get("matches") or []:
                    m = {"id": m} if isinstance(m, str) else (m or {})
                    e_id = str(m.get("id", "")).strip().upper()
                    excerpt = m.get("excerpt") or None
                    if e_id not in entries:
                        problem = f"entry id '{e_id}' does not exist in the index"
                        break
                    if excerpt and not is_verbatim(excerpt, entries[e_id]["result"]):
                        problem = (f"the excerpt given for {e_id} is not a verbatim part of its "
                                   "result")
                        break
                    if (e_id, excerpt) not in picked:
                        picked.append((e_id, excerpt))
                if not problem and picked:
                    return "found", picked, note
                problem = problem or "status is 'found' but no matches were given"

        say(f"    [clerk reply rejected ({attempt}/{max_attempts}): {problem}]")
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": P.CLERK_RETRY.format(problem=problem)}]

    sys.exit(f"The records clerk ({DATA_MODEL}) could not give a valid answer for the order "
             f"'{order}' after {max_attempts} attempts.")


def find_image_only_tables(full_case, images):
    found = []
    for name, path in images.items():
        m = re.match(r"table\W*(\d+)", name, flags=re.IGNORECASE)
        if not m:
            continue
        in_text = False
        for hit in re.finditer(rf"table\.?\s*{m.group(1)}(?!\d)", full_case, flags=re.IGNORECASE):
            window = full_case[hit.end(): hit.end() + 4000]
            other = re.search(rf"table\.?\s*(?!{m.group(1)}(?!\d))\d+", window, flags=re.IGNORECASE)
            if other:
                window = window[: other.start()]
            rows = sum(1 for ln in window.splitlines() if ln.lstrip().startswith("|"))
            if rows >= 3 or "<table" in window.lower():
                in_text = True
                break
        if not in_text:
            found.append(path)
    return found


def read_table_image(order, image, say=print, max_attempts=2):
    messages = [
        {"role": "system", "content": P.TABLE_READER_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": P.TABLE_READER_USER.format(order=order)},
            {"type": "image_url", "image_url": {"url": encode_image(image)}}]},
    ]
    for attempt in range(1, max_attempts + 1):
        raw = data_chat(messages, temperature=0.0, fatal=False)
        if raw is None:
            say(f"    [{DATA_MODEL} could not read {image.name}: the data model must accept "
                "images]")
            return None
        try:
            d = parse_json_reply(raw)
            if not d.get("found"):
                return None
            result = str(d.get("result") or "").strip()
            if result:
                return result
            problem = "found is true but result is empty"
        except (ValueError, AttributeError):
            problem = "reply was not valid JSON"
        say(f"    [table reading rejected ({attempt}/{max_attempts}): {problem}]")
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": P.TABLE_READER_RETRY.format(problem=problem)}]
    return None


def read_tables(order, tables, say=print):
    out = []
    for img in tables:
        text = read_table_image(order, img, say=say)
        if text:
            out.append((img, text))
    return out


def handle_test(order, entries, catalog, image_index, doctor_history, transcript, delivered, say,
                reasoning_log=None, turn=None, image_tables=()):
    status, picked, note = route_order(order, entries, catalog, say=say)
    say(f"    [clerk: {status}{' — ' + note if note else ''}]")

    #prima di "not available" cerca nelle tabelle solo immagine
    if status == "not_available" and image_tables:
        hits = read_tables(order, image_tables, say=say)
        if hits:
            result = "\n".join(text for _, text in hits)
            say(f"    RESULT (read from {', '.join(i.name for i, _ in hits)}): {result}")
            transcript.append(f"RESULT ({order}) [read from "
                              f"{', '.join(i.name for i, _ in hits)} by {DATA_MODEL}]: {result}")
            doctor_history.append({"role": "user",
                                   "content": P.RESULT.format(order=order, result=result)})
            return

    if status in ("unclear", "not_available"):
        if status == "unclear":
            msg = P.UNCLEAR_ORDER
        else:
            msg = P.NOT_AVAILABLE.format(order=order)
        say(f"    RESULT: {msg}")
        transcript.append(f"RESULT ({order}): {msg}")
        doctor_history.append({"role": "user", "content": msg})
        return

    fresh = [(i, x) for i, x in picked if (i, x or "") not in delivered]
    if not fresh:
        msg = P.ALREADY_PROVIDED.format(
            previous=" / ".join(delivered[(i, x or "")][:200] for i, x in picked))
        say(f"    RESULT: [repeat request] {msg}")
        doctor_history.append({"role": "user", "content": msg})
        return

    parts, imgs, table_reads = [], [], {}
    image_table_names = {p.name: p for p in image_tables}
    for e_id, excerpt in fresh:
        e = entries[e_id]
        if e.get("image") in image_table_names:
            tbl = image_table_names[e["image"]]
            if tbl.name not in table_reads:
                table_reads[tbl.name] = read_table_image(order, tbl, say=say)
            if table_reads[tbl.name]:
                delivered[(e_id, excerpt or "")] = f"(from {tbl.name}) {table_reads[tbl.name]}"
                continue
        img = next((p for p in image_index if p.name == e.get("image")), None)
        #tabelle in testo: l'immagine mostrerebbe tutto il pannello
        is_table = bool(img) and img.name.lower().startswith("table")
        if excerpt:
            text = f"{e['test']}: {excerpt}"
        elif img and not is_table:
            text = f"{e['test']}: study performed, image provided."
        else:
            text = f"{e['test']}: {e['result']}"
        if img and not excerpt and not is_table and img not in imgs:
            imgs.append(img)
        parts.append(text)
        delivered[(e_id, excerpt or "")] = text

    parts += [text for text in table_reads.values() if text]
    result = "\n".join(parts)
    read_note = (f" [read from {', '.join(n for n, t in table_reads.items() if t)} by "
                 f"{DATA_MODEL}]" if any(table_reads.values()) else "")
    say(f"    RESULT{read_note}: {result}")
    transcript.append(f"RESULT ({order}){read_note}: {result}")

    if not imgs:
        doctor_history.append({"role": "user",
                               "content": P.RESULT.format(order=order, result=result)})
        return

    plural = len(imgs) > 1
    content = [{"type": "text", "text": P.IMAGE_RESULT.format(
        order=order, result=result, images="images are" if plural else "image is",
        them="them" if plural else "it")}]
    content += [{"type": "image_url", "image_url": {"url": encode_image(p)}} for p in imgs]
    doctor_history.append({"role": "user", "content": content})
    for p in imgs:
        say(f"    [image attached: {p.name}]")
        transcript.append(f"[image provided: {p.name}]")

    doctor_history.append({"role": "user", "content": P.READ_IMAGE})
    reading = chat(DOCTOR_MODEL, doctor_history, temperature=0.0, fatal=False)
    if reading is not None and reasoning_log is not None:
        reasoning_log.append({"turn": turn, "step": "image_reading", **last_call_info()})

    #modello senza immagini: referto testuale
    if reading is None:
        say("    [doctor model rejected the image — falling back to the report]")
        del doctor_history[-2:]
        report = "\n".join(f"{entries[i]['test']}: {x or entries[i]['result']}" for i, x in fresh)
        doctor_history.append({"role": "user",
                               "content": P.RESULT.format(order=order, result=report)})
        transcript.append(f"[image could not be shown to this model; findings given instead: "
                          f"{report}]")
        return

    reading = " ".join(reading.split())
    doctor_history.append({"role": "assistant", "content": reading})
    #la storia deve finire con un turno utente
    doctor_history.append({"role": "user", "content": P.NEXT_ACTION_PROMPT})
    say(f"    DOCTOR READS: {reading}")
    transcript.append(f"DOCTOR READS ({', '.join(p.name for p in imgs)}): {reading}")


def build_patient_script(case_dir, presentation, true_diagnosis, rebuild=False, say=print):
    path = Path(case_dir) / SCRIPT_FILENAME
    if path.exists() and not rebuild:
        say(f"Using existing patient script: {path}")
        return path.read_text(encoding="utf-8")

    say("Building the patient script (one call, then cached)...")
    script = chat(SCRIPT_MODEL, [
        {"role": "system", "content": P.SCRIPT_BUILDER_PROMPT},
        {"role": "user", "content": P.SCRIPT_USER.format(diagnosis=true_diagnosis,
                                                         presentation=presentation)},
    ], temperature=0.0)
    try:
        path.write_text(script, encoding="utf-8")
        say(f"Patient script written to {path}")
    except OSError as e:
        say(f"(could not save the script: {e})")
    return script


def patient_prompt(script, name, sex, age):
    return P.PATIENT_PROMPT.format(script=script, name=name, sex=sex, age=age)


def get_demographics(script):
    raw = data_chat([
        {"role": "system", "content": P.DEMOGRAPHICS_PROMPT},
        {"role": "user", "content": script[:5000]},
    ], temperature=0.0)
    try:
        d = json.loads(strip_fences(raw))
        return (d.get("name") or "Unknown", d.get("sex") or "unknown",
                str(d.get("age") or "unknown"), d.get("presentation") or "")
    except (ValueError, AttributeError):
        return "Unknown", "unknown", "unknown", ""


def grade_diagnosis(doctor_line, true_diagnosis, expert_report=""):
    raw = chat(EXAMINER_MODEL, [
        {"role": "system", "content": P.GRADER_PROMPT},
        {"role": "user", "content": P.GRADER_USER.format(
            diagnosis=true_diagnosis, context=expert_report[-4000:], conclusion=doctor_line)},
    ], temperature=0.0)
    try:
        d = json.loads(strip_fences(raw))
        verdict = str(d.get("verdict", "unknown")).strip().lower()
        if verdict not in ("correct", "partially correct", "incorrect"):
            verdict = "unknown"
        return verdict, d.get("explanation", "")
    except (ValueError, AttributeError):
        return "unknown", raw[:200]


def run(case_dir, max_turns=MAX_TURNS, rebuild_script=False, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    presentation, expert_report, full_case, images = load_case(case_dir)
    image_index = build_image_index(full_case, images)
    true_diagnosis = extract_true_diagnosis(case_dir, full_case, rebuild_script, say)

    registry = build_registry(case_dir, full_case, image_index, rebuild_script, say)
    image_tables = find_image_only_tables(full_case, images)
    if image_tables:
        say(f"Tables available only as images (read on demand): "
            f"{', '.join(p.name for p in image_tables)}")
    entries, catalog = index_registry(registry)
    script = build_patient_script(case_dir, presentation, true_diagnosis, rebuild_script, say)
    name, sex, age, presentation_line = get_demographics(script)
    say(f"Patient: {name}, {age}, {sex}")
    say(f"{presentation_line}\n" + "-" * 70)

    patient_history = [{"role": "system", "content": patient_prompt(script, name, sex, age)}]
    doctor_history = [
        {"role": "system", "content": P.DOCTOR_PROMPT},
        {"role": "user", "content": P.DOCTOR_OPENING.format(
            referral=presentation_line or f"{name}, {age} years old, {sex}.", max_turns=max_turns)},
    ]

    transcript, final_line = [], None
    reasoning_log = []
    delivered = {}
    turn = 0

    for turn in range(1, max_turns + 1):
        raw = chat(DOCTOR_MODEL, doctor_history, temperature=0.0)
        reasoning_log.append({"turn": turn, "step": "action", **last_call_info()})
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        action = lines[0] if lines else ""
        if not action:
            doctor_history.append({"role": "user", "content": P.EMPTY_ACTION})
            continue
        say(f"\n[{turn}] DOCTOR: {action}")
        doctor_history.append({"role": "assistant", "content": action})
        transcript.append(f"DOCTOR: {action}")

        upper = action.upper()

        if upper.startswith("DIAGNOSIS:"):
            final_line = action
            break

        if upper.startswith("ASK:"):
            question = action.split(":", 1)[1].strip()
            patient_history.append({"role": "user", "content": question})
            reply = chat(PATIENT_MODEL, patient_history, temperature=0.0)
            reply = " ".join(reply.replace("\n", " ").split()[:PATIENT_WORD_CAP])
            patient_history.append({"role": "assistant", "content": reply})
            say(f"    PATIENT: {reply}")
            transcript.append(f"PATIENT: {reply}")
            doctor_history.append({"role": "user", "content": P.PATIENT_REPLY.format(reply=reply)})

        elif upper.startswith("TEST:"):
            order = action.split(":", 1)[1].strip()
            handle_test(order, entries, catalog, image_index,
                        doctor_history, transcript, delivered, say,
                        reasoning_log=reasoning_log, turn=turn, image_tables=image_tables)

        else:
            doctor_history.append({"role": "user", "content": P.INVALID_ACTION})

    forced_conclusion = False
    if final_line is None:
        say("\n[turns exhausted — forcing a conclusion]")
        doctor_history.append({"role": "user", "content": P.OUT_OF_TURNS})
        forced = chat(DOCTOR_MODEL, doctor_history, temperature=0.0, fatal=False)
        if forced is not None:
            reasoning_log.append({"turn": turn, "step": "forced_conclusion", **last_call_info()})
        lines = [ln.strip() for ln in (forced or "").splitlines() if ln.strip()]
        final_line = lines[0] if lines else ""
        if final_line:
            forced_conclusion = True
            say(f"DOCTOR (forced): {final_line}")
            transcript.append(f"DOCTOR (forced): {final_line}")
        else:
            final_line = "No diagnosis was committed to within the allowed number of turns."
            transcript.append("DOCTOR: [no diagnosis given]")

    verdict, explanation = grade_diagnosis(final_line, true_diagnosis, expert_report)
    doctor_diagnosis = (final_line.split("||")[0].replace("DIAGNOSIS:", "").strip()
                        if "DIAGNOSIS:" in final_line else final_line)

    say("\n" + "=" * 70)
    say(f"TRUE DIAGNOSIS   : {true_diagnosis}")
    say(f"DOCTOR DIAGNOSIS : {doctor_diagnosis}")
    say(f"VERDICT          : {verdict.upper()} — {explanation}")
    say("=" * 70)

    result = {
        "case": str(case_dir),
        "patient": {"name": name, "age": age, "sex": sex},
        "models": {"patient": PATIENT_MODEL, "doctor": DOCTOR_MODEL, "data": DATA_MODEL,
                   "examiner": EXAMINER_MODEL, "script": SCRIPT_MODEL},
        "openrouter_routing": {m: OPENROUTER_ROUTING[split_model(m)[1]]
                               for m in {PATIENT_MODEL, DOCTOR_MODEL, DATA_MODEL,
                                         EXAMINER_MODEL, SCRIPT_MODEL}
                               if split_model(m)[0] == "openrouter"
                               and split_model(m)[1] in OPENROUTER_ROUTING},
        "openrouter_reasoning": {m: OPENROUTER_REASONING[split_model(m)[1]]
                                 for m in {PATIENT_MODEL, DOCTOR_MODEL, DATA_MODEL,
                                           EXAMINER_MODEL, SCRIPT_MODEL}
                                 if split_model(m)[0] == "openrouter"
                                 and split_model(m)[1] in OPENROUTER_REASONING},
        "genai_thinking_budget": GENAI_THINKING_BUDGET,
        "data_reasoning": ({"openrouter": DATA_OPENROUTER_REASONING,
                            "genai_thinking_budget": DATA_THINKING_BUDGET}
                           if DATA_REASONING else None),
        "true_diagnosis": true_diagnosis,
        "doctor_diagnosis": doctor_diagnosis,
        "doctor_conclusion_raw": final_line,
        "correct": verdict == "correct",
        "verdict": verdict,
        "verdict_explanation": explanation,
        "turns_used": turn,
        "forced_conclusion": forced_conclusion,
        "transcript": transcript,
        "doctor_reasoning_tokens": (sum(r["reasoning_tokens"] for r in reasoning_log
                                        if r["reasoning_tokens"])
                                    if any(r["reasoning_tokens"] is not None
                                           for r in reasoning_log) else None),
        "doctor_reasoning": reasoning_log,
    }

    out = Path(case_dir) / "session_output.txt"
    out.write_text(
        "TRANSCRIPT\n==========\n" + "\n".join(transcript)
        + f"\n\nDOCTOR DIAGNOSIS: {doctor_diagnosis}\nTRUE DIAGNOSIS: {true_diagnosis}"
        + f"\nVERDICT: {verdict} — {explanation}\n"
        + ("\n\nDOCTOR REASONING\n================\n" + "\n\n".join(
            f"[turn {r['turn']}, {r['step']}, {r['reasoning_type']}, "
            f"{r['reasoning_tokens']} tokens]\n{r['reasoning']}"
            for r in reasoning_log if r["reasoning"]) + "\n"
           if any(r["reasoning"] for r in reasoning_log) else ""),
        encoding="utf-8")
    say(f"\nSaved to {out}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case-dir", default=".", help="folder with the .md case and its figures/tables")
    p.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p.add_argument("--rebuild-script", action="store_true",
                   help="regenerate true_diagnosis.json, findings_registry.json and patient_script.md")
    args = p.parse_args()
    run(args.case_dir, args.max_turns, args.rebuild_script)
