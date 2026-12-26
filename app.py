"""FastAPI: streaming chat (SSE) and today's usage."""
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

import llm

app = FastAPI(title="Streaming Chat")


class Prompt(BaseModel):
    prompt: str = Field(min_length=1)


def sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


@app.post("/chat/stream")
def chat_stream(body: Prompt):
    # Check the limit before streaming, while we can still send an error status
    try:
        llm.check_limit([{"role": "user", "content": body.prompt}])
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error))

    def events():
        try:
            for token in llm.stream_openai(body.prompt):
                yield sse({"token": token})
        except OpenAIError:
            yield sse({"error": "LLM request failed"})
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.get("/usage")
def usage():
    return llm.today_usage()
