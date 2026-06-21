from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

import httpx
from openai import AsyncOpenAI

from kama_claude.core.bus.events import (
    LlmModelSelectedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
)
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats

# 兼容服务通常没有公开 context window，统一按 200k 估算，仅用于 context_pct 显示
_DEFAULT_CONTEXT_WINDOW = 200_000

_MAX_STREAM_RETRIES = 3
_RETRY_BACKOFF_S = (1.0, 2.0, 4.0)

log = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the available tools to complete the user's goal. "
    "When the goal is fully achieved, respond with a final answer and do not call any more tools."
)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 将 Anthropic 风格的 tool schema 转换为 OpenAI function-tool 格式
def _to_openai_tools(tool_schemas: list[dict[str, object]]) -> list[dict[str, object]]:
    tools: list[dict[str, object]] = []
    for t in tool_schemas:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
        )
    return tools


# 将 Anthropic 风格的 messages 列表转换为 OpenAI chat completion 格式
# 关键映射：
#   - assistant content blocks（text/tool_use）→ assistant.content + tool_calls
#   - user 的 tool_result block → 独立的 role="tool" 消息
#   - thinking blocks 在 OpenAI 协议中无对应概念，直接丢弃
def _to_openai_messages(
    messages: list[dict[str, object]], system: str | None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")

        if role == "user":
            if isinstance(content, str):
                out.append({"role": "user", "content": content})
            elif isinstance(content, list):
                tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                text_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"]
                if tool_results:
                    # 每个 tool_result 一条独立 role="tool" 消息
                    for tr in tool_results:
                        c = tr.get("content", "")
                        if isinstance(c, list):
                            # 罕见情况：嵌套结构，扁平化为文本
                            c = "\n".join(
                                str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in c
                            )
                        out.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tr.get("tool_use_id", "")),
                                "content": str(c),
                            }
                        )
                    if text_blocks:
                        # 工具结果 + 附加文本时，文本作为新的 user 消息
                        out.append(
                            {
                                "role": "user",
                                "content": "\n".join(str(b.get("text", "")) for b in text_blocks),
                            }
                        )
                else:
                    # 纯文本 block
                    out.append(
                        {
                            "role": "user",
                            "content": "\n".join(
                                str(b.get("text", "")) for b in content if isinstance(b, dict)
                            ),
                        }
                    )

        elif role == "assistant":
            if isinstance(content, str):
                out.append({"role": "assistant", "content": content})
                continue
            if not isinstance(content, list):
                continue
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                btype = b.get("type")
                if btype == "text":
                    texts.append(str(b.get("text", "")))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(b.get("id", "")),
                            "type": "function",
                            "function": {
                                "name": str(b.get("name", "")),
                                "arguments": json.dumps(b.get("input", {}), ensure_ascii=False),
                            },
                        }
                    )
                # thinking blocks dropped — OpenAI 协议无对应字段
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            assistant_msg["content"] = "\n".join(texts) if texts else None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            out.append(assistant_msg)

    return out


class OpenAIProvider:
    # 初始化 OpenAI 兼容客户端；client 可在测试时注入以跳过 API key 检查
    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise SystemExit(
                    "OPENAI_API_KEY (or ANTHROPIC_API_KEY) not set for OpenAI-compatible provider"
                )
            kwargs: dict[str, Any] = {"api_key": key}
            if base_url:
                kwargs["base_url"] = base_url
            self._client: Any = AsyncOpenAI(**kwargs)
        else:
            self._client = client
        self._model = model

    # 流式调用 OpenAI 兼容 /v1/chat/completions，逐 token 发布事件并返回 LlmResponse
    async def chat(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        await bus.publish(
            LlmModelSelectedEvent(run_id=run_id, model=self._model, strategy="static", ts=_now())
        )

        oai_messages = _to_openai_messages(messages, system or _SYSTEM_PROMPT)
        oai_tools = _to_openai_tools(tool_schemas)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": oai_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if oai_tools:
            kwargs["tools"] = oai_tools

        text_parts: list[str] = []
        # tool_calls 累积器：index → {"id", "name", "arguments"}
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage_input = 0
        usage_output = 0

        for attempt in range(1, _MAX_STREAM_RETRIES + 1):
            text_parts = []
            tool_acc = {}
            finish_reason = None
            usage_input = 0
            usage_output = 0
            try:
                stream = await self._client.chat.completions.create(**kwargs)
                async for chunk in stream:
                    # usage 通常在最后一条 chunk，choices 可能为空
                    if getattr(chunk, "usage", None) is not None:
                        usage_input = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                        usage_output = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    # 文本增量
                    if getattr(delta, "content", None):
                        token_text = delta.content
                        if attempt == 1:
                            await bus.publish(
                                LlmTokenEvent(run_id=run_id, token=token_text, ts=_now())
                            )
                        text_parts.append(token_text)
                    # 工具调用增量：按 index 累积
                    raw_tc = getattr(delta, "tool_calls", None) or []
                    for tc_delta in raw_tc:
                        idx = getattr(tc_delta, "index", 0) or 0
                        slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if getattr(tc_delta, "id", None):
                            slot["id"] = tc_delta.id
                        fn = getattr(tc_delta, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                slot["name"] = fn.name
                            if getattr(fn, "arguments", None):
                                slot["arguments"] += fn.arguments
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
                break  # success
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
                if attempt == _MAX_STREAM_RETRIES:
                    log.error(
                        "openai stream failed after %d attempts run_id=%s step=%d: %s",
                        _MAX_STREAM_RETRIES, run_id, step, exc,
                    )
                    raise
                delay = _RETRY_BACKOFF_S[attempt - 1]
                log.warning(
                    "openai stream dropped (attempt %d/%d) run_id=%s step=%d: %s — retrying in %.0fs",
                    attempt, _MAX_STREAM_RETRIES, run_id, step, exc, delay,
                )
                await asyncio.sleep(delay)

        # Anthropic stop_reason 映射：tool_calls → "tool_use"；其它 → "end_turn"
        stop_reason = "tool_use" if (finish_reason == "tool_calls" or tool_acc) else "end_turn"

        tool_calls: list[ToolCallBlock] = []
        for idx in sorted(tool_acc.keys()):
            slot = tool_acc[idx]
            if not slot["name"]:
                continue
            try:
                args = json.loads(slot["arguments"] or "{}")
            except json.JSONDecodeError:
                log.warning(
                    "openai tool_call arguments not valid JSON, falling back to empty dict: %s",
                    slot["arguments"][:200],
                )
                args = {}
            tool_calls.append(
                ToolCallBlock(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    input=args if isinstance(args, dict) else {"value": args},
                )
            )

        context_pct = usage_input / _DEFAULT_CONTEXT_WINDOW if usage_input else 0.0
        await bus.publish(
            LlmUsageEvent(
                run_id=run_id,
                input_tokens=usage_input,
                output_tokens=usage_output,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=context_pct,
                ts=_now(),
            )
        )

        return LlmResponse(
            stop_reason=stop_reason,
            tool_calls=tool_calls,
            text="".join(text_parts),
            thinking_blocks=[],  # OpenAI 协议不支持 extended thinking
            usage=UsageStats(
                input_tokens=usage_input,
                output_tokens=usage_output,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=context_pct,
            ),
        )
