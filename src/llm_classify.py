"""Step 3-4: classify complaints with an LLM, zero-shot or few-shot.

Two free back ends:
    gemini  Google Gemini API free tier (default). Needs GEMINI_API_KEY. Nothing to install.
    ollama  Open-source model running locally through Ollama.

Results are cached in results/llm_<mode>_<model>.jsonl, one line per complaint,
so you can stop and restart at any time (or continue the next day after hitting
a daily quota) without redoing finished rows.

Every row also stores a hash of the prompt that produced it. Tuning runs
(--limit or --split train) get one file per prompt version, so editing the prompt
always triggers a fresh run. A full test run refuses to mix two prompt versions;
pass --restart to set the old results aside and start again.

Usage:
    python src/llm_classify.py --mode zero
    python src/llm_classify.py --mode few
    python src/llm_classify.py --mode few --limit 20 --split train   # tune the prompt
    python src/llm_classify.py --mode zero --restart                  # prompt changed, redo
    python src/llm_classify.py --mode zero --mock                     # test without a model
    python src/llm_classify.py --mode few --backend ollama --model qwen2.5:7b
"""
import argparse
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, create_model

import config as C

SYSTEM_PROMPT = """You classify US consumer financial complaints into exactly one product category.
Read the complaint and pick the single category that best describes the product the complaint is about.
Text like XXXX is redacted personal information; ignore it.
Answer only with JSON that matches the schema."""


def build_schema(categories: list[str]) -> type[BaseModel]:
    """A pydantic model whose `category` can only be one of our labels."""
    return create_model(
        "Classification",
        category=(Literal[tuple(categories)], ...),
        confidence=(float, Field(ge=0, le=1, description="0 to 1, how sure you are")),
        reason=(str, Field(description="One short sentence")),
    )


def build_system(categories: list[str], fewshot: pd.DataFrame | None) -> str:
    """Instructions, category list and, in few-shot mode, the labelled examples.

    Examples show only text and category. Showing a made-up confidence would
    anchor the model on that number and spoil the calibration analysis.
    """
    system = SYSTEM_PROMPT + "\n\nCategories:\n" + "\n".join(f"- {c}" for c in categories)
    if fewshot is not None:
        examples = [
            f"Example {i}\nComplaint:\n{row[C.COL_TEXT]}\nCorrect category: {row[C.COL_LABEL]}"
            for i, (_, row) in enumerate(fewshot.iterrows(), 1)
        ]
        system += "\n\nLabelled examples:\n\n" + "\n\n".join(examples)
    return system


def prompt_hash(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()[:8]


def post_json(url: str, payload: dict, headers: dict | None = None, retries: int = 6) -> dict:
    """POST with retries. Waits longer on 429 (rate limit) errors."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            # Check the full body: the quota name comes after a long message
            body = exc.read().decode(errors="ignore")
            if exc.code == 429 and "PerDay" in body:
                raise SystemExit("Daily free quota used up. Rerun the same command after midnight "
                                 "Pacific time; finished rows are cached and will be skipped.")
            if exc.code == 429 and attempt < retries - 1:
                wait = 30 * (attempt + 1)
                print(f"  rate limited, waiting {wait}s ({body[:120]})")
                time.sleep(wait)
                continue
            if exc.code >= 500 and attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise SystemExit(f"HTTP {exc.code}: {body[:500]}\n"
                             "If this is a daily quota, rerun tomorrow; cached rows are kept.")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries - 1:
                raise
            print(f"  retrying after error: {exc}")
            time.sleep(5 * (attempt + 1))


# ---------- back ends: each returns (raw_text, prompt_tokens, output_tokens) ----------

def call_gemini(model: str, system: str, text: str, categories: list[str]):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY first (see 运行指南.md).")
    base = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
    schema = {
        "type": "OBJECT",
        "properties": {
            "category": {"type": "STRING", "enum": categories},
            "confidence": {"type": "NUMBER", "description": "0 to 1, how sure you are"},
            "reason": {"type": "STRING", "description": "One short sentence"},
        },
        "required": ["category", "confidence", "reason"],
    }
    # No temperature: Gemini 3.5 ignores it, and later models will reject it
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": f"Complaint:\n{text}"}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema},
    }
    resp = post_json(f"{base}/models/{model}:generateContent", payload, headers={"x-goog-api-key": key})
    try:
        raw = resp["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raw = json.dumps(resp)[:300]          # e.g. blocked by a safety filter; recorded as INVALID
    usage = resp.get("usageMetadata", {})
    out_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return raw, usage.get("promptTokenCount", 0), out_tokens


def call_ollama(model: str, system: str, text: str, json_schema: dict):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": f"Complaint:\n{text}"}],
        "stream": False,
        "format": json_schema,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    resp = post_json(C.OLLAMA_URL, payload)
    return resp["message"]["content"], resp.get("prompt_eval_count", 0), resp.get("eval_count", 0)


def call_mock(categories: list[str]):
    """Fake model output so the pipeline can be tested without any model."""
    cat = random.choice(categories)
    return json.dumps({"category": cat, "confidence": round(random.random(), 2), "reason": "mock"}), 0, 0


def load_cache(out_path, p_hash: str, restart: bool) -> set:
    """Ids already classified with this exact prompt."""
    if not out_path.exists():
        return set()
    if restart:
        backup = out_path.with_name(f"{out_path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.old")
        out_path.rename(backup)
        print(f"Old results moved to {backup.name}")
        return set()
    rows = [json.loads(line) for line in out_path.read_text().splitlines() if line]
    if any(r.get("prompt_hash") != p_hash for r in rows):
        raise SystemExit(f"{out_path.name} was produced with a different prompt. Add --restart to "
                         "set it aside and run again, or undo the prompt change to continue.")
    return {r["id"] for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero", "few"], required=True)
    ap.add_argument("--backend", choices=["gemini", "ollama"], default="gemini")
    ap.add_argument("--model", default=None, help="defaults set in config.py")
    ap.add_argument("--rpm", type=float, default=C.GEMINI_RPM, help="max requests per minute (gemini)")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--limit", type=int, default=None, help="only N random rows")
    ap.add_argument("--restart", action="store_true", help="set existing results aside and start again")
    ap.add_argument("--mock", action="store_true", help="no model, random answers")
    args = ap.parse_args()
    model = args.model or (C.GEMINI_MODEL if args.backend == "gemini" else C.OLLAMA_MODEL)

    categories = C.CATEGORIES_PATH.read_text().splitlines()
    Schema = build_schema(categories)
    fewshot = pd.read_csv(C.FEWSHOT_PATH) if args.mode == "few" else None
    system = build_system(categories, fewshot)
    p_hash = prompt_hash(system)

    df = pd.read_csv(C.TEST_PATH if args.split == "test" else C.TRAIN_PATH)
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=C.SEED)

    model_tag = "mock" if args.mock else C.model_tag(model)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    is_full_test = args.split == "test" and not args.limit
    suffix = "" if is_full_test else f"_{args.split}{args.limit or ''}_{p_hash}"
    out_path = C.RESULTS_DIR / f"llm_{args.mode}_{model_tag}{suffix}.jsonl"

    done = load_cache(out_path, p_hash, args.restart)
    todo = df[~df[C.COL_ID].isin(done)]
    print(f"{model_tag}, prompt {p_hash}: {len(done)} cached, {len(todo)} to run -> {out_path.name}")

    min_gap = 60.0 / args.rpm if (args.backend == "gemini" and not args.mock) else 0
    random.seed(C.SEED)
    correct = 0
    last_call = 0.0
    with out_path.open("a") as f:
        for i, (_, row) in enumerate(todo.iterrows(), 1):
            wait = min_gap - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            last_call = time.time()
            start = time.perf_counter()
            if args.mock:
                raw, p_tok, o_tok = call_mock(categories)
            elif args.backend == "gemini":
                raw, p_tok, o_tok = call_gemini(model, system, row[C.COL_TEXT], categories)
            else:
                raw, p_tok, o_tok = call_ollama(model, system, row[C.COL_TEXT], Schema.model_json_schema())
            latency = time.perf_counter() - start

            try:
                parsed = Schema.model_validate_json(raw)
                pred, conf, reason, valid = parsed.category, parsed.confidence, parsed.reason, True
            except ValidationError:
                pred, conf, reason, valid = "INVALID", None, raw[:200], False

            record = {
                "id": int(row[C.COL_ID]),
                "label": row[C.COL_LABEL],
                "pred": pred,
                "confidence": conf,
                "reason": reason,
                "valid": valid,
                "latency_s": round(latency, 3),
                "prompt_tokens": p_tok,
                "output_tokens": o_tok,
                "model": model_tag,
                "mode": args.mode,
                "prompt_hash": p_hash,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            correct += pred == row[C.COL_LABEL]
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  running accuracy {correct / i:.3f}  last {latency:.1f}s")


if __name__ == "__main__":
    main()
