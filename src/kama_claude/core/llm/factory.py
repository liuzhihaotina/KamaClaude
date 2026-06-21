from __future__ import annotations

from kama_claude.core.config import LlmConfig
from kama_claude.core.llm.base import LLMProvider
from kama_claude.core.llm.openai_provider import OpenAIProvider
from kama_claude.core.llm.provider import AnthropicProvider


# 按配置创建 LLM provider 实例；唯一的 provider 工厂入口
def build_provider(llm: LlmConfig) -> LLMProvider:
    if llm.provider == "openai":
        return OpenAIProvider(
            model=llm.default_model,
            base_url=llm.base_url or None,
        )
    # 默认及 "anthropic"
    return AnthropicProvider(model=llm.default_model)
