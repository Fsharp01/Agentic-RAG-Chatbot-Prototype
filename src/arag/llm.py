from functools import lru_cache

from langchain_ollama import ChatOllama

from arag.config import settings


@lru_cache(maxsize=1)
def llm() -> ChatOllama:
    # reasoning=False: gemma4 thinking mode costs ~5x latency on judgment calls
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        reasoning=False,
        keep_alive="30m",
        num_predict=1024,
    )
