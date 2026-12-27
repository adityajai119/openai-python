from __future__ import annotations

import json
from typing import Any

import pytest

from openai import OpenAI, AsyncOpenAI
from tests.respx2 import MockRouter
from openai.lib.streaming.chat import (
    LogprobsContentDoneEvent,
    LogprobsRefusalDoneEvent,
    LogprobsContentDeltaEvent,
    LogprobsRefusalDeltaEvent,
)

from ...conftest import base_url


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["content", "refusal"])
@pytest.mark.parametrize("late_choice", [True, False], ids=["late-choice", "same-chunk"])
async def test_choice_first_chunk_logprobs_counted_once(
    client: OpenAI,
    async_client: AsyncOpenAI,
    respx2_mock: MockRouter,
    sync: bool,
    kind: str,
    late_choice: bool,
) -> None:
    def choice(index: int, text: str) -> dict[str, Any]:
        return {
            "index": index,
            "delta": {"role": "assistant", kind: text},
            "logprobs": {kind: [{"token": text, "logprob": -0.5, "top_logprobs": []}]},
        }

    base = {"id": "chat_test", "created": 0, "model": "test", "object": "chat.completion.chunk"}
    chunks: list[dict[str, Any]] = [
        {**base, "choices": [choice(0, "A")] if late_choice else [choice(0, "A"), choice(1, "B")]},
    ]
    if late_choice:
        chunks.append({**base, "choices": [choice(1, "B")]})
    chunks.append(
        {
            **base,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"},
                {"index": 1, "delta": {}, "finish_reason": "stop"},
            ],
        }
    )
    wire = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    respx2_mock.post("/chat/completions").respond(content=wire, headers={"content-type": "text/event-stream"})

    if sync:
        with client.chat.completions.stream(model="test", messages=[], n=2, logprobs=True) as stream:
            events = list(stream)
            choices = stream.get_final_completion().choices
    else:
        async with async_client.chat.completions.stream(model="test", messages=[], n=2, logprobs=True) as async_stream:
            events = [event async for event in async_stream]
            choices = (await async_stream.get_final_completion()).choices

    assert choices[0].message.content == ("A" if kind == "content" else None)
    assert choices[1].message.content == ("B" if kind == "content" else None)
    assert choices[0].message.refusal == ("A" if kind == "refusal" else None)
    assert choices[1].message.refusal == ("B" if kind == "refusal" else None)
    assert [[entry.token for entry in (getattr(choice.logprobs, kind) or [])] for choice in choices] == [["A"], ["B"]]

    if kind == "content":
        snapshots = [
            [entry.token for entry in event.snapshot]
            for event in events
            if isinstance(event, LogprobsContentDeltaEvent)
        ]
        done = sorted(
            [entry.token for entry in event.content] for event in events if isinstance(event, LogprobsContentDoneEvent)
        )
    else:
        snapshots = [
            [entry.token for entry in event.snapshot]
            for event in events
            if isinstance(event, LogprobsRefusalDeltaEvent)
        ]
        done = sorted(
            [entry.token for entry in event.refusal] for event in events if isinstance(event, LogprobsRefusalDoneEvent)
        )
    assert snapshots == [["A"], ["B"]]
    assert done == [["A"], ["B"]]
