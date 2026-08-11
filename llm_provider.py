"""
Small abstraction so rag_pipeline.py doesn't care whether generation happens
via the OpenAI API or a local Ollama model. Pick the provider in config.py.
"""
import config


def generate(prompt: str) -> str:
    if config.LLM_PROVIDER == "openai":
        return _generate_openai(prompt)
    elif config.LLM_PROVIDER == "groq":
        return _generate_groq(prompt)
    elif config.LLM_PROVIDER == "ollama":
        return _generate_ollama(prompt)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER}")


def _generate_openai(prompt: str) -> str:
    from openai import OpenAI

    if not config.OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to a .env file, or set RAG_LLM_PROVIDER=groq "
            "(free API) or RAG_LLM_PROVIDER=ollama (free local) instead."
        )
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.GENERATION_TEMPERATURE,
        max_tokens=config.MAX_OUTPUT_TOKENS,
    )
    return response.choices[0].message.content.strip()


def _generate_groq(prompt: str) -> str:
    # Groq exposes an OpenAI-compatible API, so we reuse the openai SDK
    # and just point it at Groq's base_url with a Groq API key.
    from openai import OpenAI

    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
            "and add it to your .env file as GROQ_API_KEY=..."
        )
    client = OpenAI(api_key=config.GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.GENERATION_TEMPERATURE,
        max_tokens=config.MAX_OUTPUT_TOKENS,
    )
    return response.choices[0].message.content.strip()


def _generate_ollama(prompt: str) -> str:
    import ollama

    client = ollama.Client(host=config.OLLAMA_HOST)
    response = client.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": config.GENERATION_TEMPERATURE},
    )
    return response["message"]["content"].strip()
