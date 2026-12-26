"""SDK calls, token counting, cost and call logging."""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import tiktoken
from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
MAX_INPUT_TOKENS = int(os.getenv("MAX_INPUT_TOKENS", "2000"))
MAX_OUTPUT_TOKENS = 1000
# USD per 1 million tokens (input, output). Check the providers' pricing pages.
PRICES = {"gpt-6-luna": (0.10, 0.50), "claude-haiku-5-5": (0.10, 0.50)}

try:
    encoding = tiktoken.get_encoding("o200k_base")
except Exception:  # encoding file could not be downloaded
    encoding = None


def is_mock(key_name: str) -> bool:
    return "--mock" in sys.argv or not os.getenv(key_name)


def count_tokens(messages: list) -> int:
    """Approximate input tokens (tiktoken is exact only for OpenAI text)."""
    def size(text):
        return len(encoding.encode(text)) if encoding else len(text) // 4
    return 3 + sum(4 + size(m["content"]) for m in messages)


def check_limit(messages: list):
    used = count_tokens(messages)
    if used > MAX_INPUT_TOKENS:
        log_call("none", 0, 0, "refused")
        raise ValueError(f"Request has {used} tokens, limit is {MAX_INPUT_TOKENS}")


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICES:
        return 0.0  # unknown model: add it to PRICES
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def log_file() -> Path:
    return Path(os.getenv("LOG_FILE", "calls.jsonl"))


def log_call(model, input_tokens, output_tokens, status="ok", mock=False):
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": 0.0 if mock else cost(model, input_tokens, output_tokens),
        "status": status,
        "mock": mock,
    }
    with log_file().open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    return record


def today_usage() -> dict:
    today = datetime.now().date().isoformat()
    records = []
    if log_file().exists():
        for line in log_file().read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["time"].startswith(today):
                records.append(record)
    total_in = sum(r["input_tokens"] for r in records)
    total_out = sum(r["output_tokens"] for r in records)
    return {"date": today, "calls": len(records), "input_tokens": total_in,
            "output_tokens": total_out, "total_tokens": total_in + total_out,
            "cost_usd": round(sum(r["cost_usd"] for r in records), 8)}


def openai_options() -> dict:
    options = {"model": OPENAI_MODEL, "max_completion_tokens": MAX_OUTPUT_TOKENS}
    if OPENAI_MODEL.startswith("gpt-6"):
        options["reasoning_effort"] = "none"  # fastest, lowest cost
    return options


def finish(answer, model, input_tokens, output_tokens, mock=False):
    record = log_call(model, input_tokens, output_tokens, mock=mock)
    return {"answer": answer, "model": model, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "cost_usd": record["cost_usd"]}


def ask_openai(prompt: str) -> dict:
    messages = [{"role": "user", "content": prompt}]
    check_limit(messages)
    if is_mock("OPENAI_API_KEY"):
        time.sleep(1.0)
        return finish("Mock OpenAI answer.", OPENAI_MODEL, count_tokens(messages), 4, True)
    response = OpenAI().chat.completions.create(messages=messages, **openai_options())
    return finish(response.choices[0].message.content, OPENAI_MODEL,
                  response.usage.prompt_tokens, response.usage.completion_tokens)


def ask_claude(prompt: str, system: str) -> dict:
    messages = [{"role": "user", "content": prompt}]
    check_limit([{"role": "system", "content": system}] + messages)
    if is_mock("ANTHROPIC_API_KEY"):
        time.sleep(1.0)
        return finish("Mock Claude answer.", CLAUDE_MODEL, count_tokens(messages), 4, True)
    # Claude takes the system prompt as its own parameter, not as a message
    response = Anthropic().messages.create(
        model=CLAUDE_MODEL, max_tokens=MAX_OUTPUT_TOKENS, system=system, messages=messages)
    text = "".join(block.text for block in response.content if block.type == "text")
    return finish(text, CLAUDE_MODEL,
                  response.usage.input_tokens, response.usage.output_tokens)


def stream_openai(prompt: str):
    """Yield text pieces; log usage when the stream ends."""
    messages = [{"role": "user", "content": prompt}]
    mock = is_mock("OPENAI_API_KEY")
    usage, text, status = None, "", "incomplete"
    try:
        if mock:
            for word in "This is a mock streamed answer.".split():
                time.sleep(0.15)
                text += word + " "
                yield word + " "
        else:
            stream = OpenAI().chat.completions.create(
                messages=messages, stream=True,
                stream_options={"include_usage": True}, **openai_options())
            for chunk in stream:
                if chunk.usage:  # arrives in the last chunk
                    usage = chunk.usage
                if chunk.choices and chunk.choices[0].delta.content:
                    text += chunk.choices[0].delta.content
                    yield chunk.choices[0].delta.content
        status = "ok"
    finally:  # also runs if the client disconnects
        if usage:
            log_call(OPENAI_MODEL, usage.prompt_tokens, usage.completion_tokens, status)
        else:  # no usage received, so estimate
            log_call(OPENAI_MODEL, count_tokens(messages),
                     count_tokens([{"content": text}]), status, mock)
