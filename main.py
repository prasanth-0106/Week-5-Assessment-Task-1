"""Demo: both SDKs, then time to first token."""
import time

import llm

PROMPT = "Explain streaming in LLM APIs in 100 words."


def show(title, result):
    print(f"\n{title}\nAnswer: {result['answer']}\nModel: {result['model']}")
    print(f"Tokens: {result['input_tokens']} in, {result['output_tokens']} out "
          f"| Cost: ${result['cost_usd']:.8f}")


def main():
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        if llm.is_mock(key):
            print(f"MOCK mode for {key.split('_')[0]} (timings are fake)")

    show("--- OpenAI ---", llm.ask_openai(PROMPT))
    show("--- Claude ---", llm.ask_claude(PROMPT, "You are a concise teacher."))

    start = time.perf_counter()
    llm.ask_openai(PROMPT)
    full = time.perf_counter() - start

    start, first = time.perf_counter(), None
    for _ in llm.stream_openai(PROMPT):
        if first is None:
            first = time.perf_counter() - start
    print(f"\nNon-streaming: first output after {full:.1f} s | "
          f"Streaming: first token after {first:.1f} s")


if __name__ == "__main__":
    main()
