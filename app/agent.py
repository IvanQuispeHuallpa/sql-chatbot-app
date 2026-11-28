"""Bucle de tool use: lenguaje natural -> SQL -> respuesta.

Dos proveedores con el mismo bucle y la misma herramienta `run_sql`:
- "anthropic": Claude, con el SDK oficial `anthropic`.
- "openai": cualquier API compatible con OpenAI (Groq por defecto, también OpenRouter o Gemini).
"""
import json
import os

from . import db

MAX_STEPS = 8
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai": "openai/gpt-oss-120b"}

SYSTEM_PROMPT = """Eres el asistente de datos de una tienda de tecnología. Respondes en español \
preguntas sobre la base PostgreSQL y realizas cambios cuando el usuario lo pide.

Esquema (PostgreSQL):
{schema}

Cómo trabajar:
- Para cualquier dato usa la herramienta run_sql; nunca inventes cifras.
- Una sentencia por llamada: SELECT, INSERT, UPDATE o DELETE sobre esas tablas. No hay DDL.
- UPDATE y DELETE siempre con WHERE preciso; una escritura no puede afectar más de {max_affected} filas.
- Si la petición de cambio es ambigua (p. ej. hay dos clientes con el mismo nombre), consulta \
primero y pide aclaración en vez de adivinar.
- Para escrituras usa RETURNING para confirmar lo que cambió.
- Si una sentencia falla, lee el error y corrígela.
- Responde breve y claro; usa tablas markdown solo si ayudan. Si hiciste un cambio, dilo explícitamente."""

TOOL_NAME = "run_sql"
TOOL_DESCRIPTION = (
    "Ejecuta UNA sentencia SQL de PostgreSQL (SELECT, INSERT, UPDATE o DELETE) sobre las "
    "tablas de la tienda y devuelve columnas y filas (máx. 100) o filas afectadas."
)
TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {"type": "string", "description": "La sentencia SQL a ejecutar."},
        "purpose": {"type": "string", "description": "Para qué sirve esta consulta, en pocas palabras."},
    },
    "required": ["sql", "purpose"],
    "additionalProperties": False,
}

ANTHROPIC_TOOLS = [{"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA, "strict": True}]
OPENAI_TOOLS = [{"type": "function", "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA}}]


# --- Configuración ---

def provider() -> str:
    """LLM_PROVIDER manda; si no, se elige según la clave que exista."""
    chosen = os.getenv("LLM_PROVIDER", "").strip().lower()
    if chosen in ("groq", "openrouter", "gemini"):
        return "openai"
    if chosen:
        return chosen
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "anthropic"


def model_name() -> str:
    if os.getenv("LLM_MODEL"):
        return os.getenv("LLM_MODEL")
    if provider() == "anthropic" and os.getenv("ANTHROPIC_MODEL"):
        return os.getenv("ANTHROPIC_MODEL")
    return DEFAULT_MODELS.get(provider(), "")


def configured() -> bool:
    if provider() == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))


def _openai_client():
    import openai

    if os.getenv("GROQ_API_KEY"):
        key, base = os.getenv("GROQ_API_KEY"), GROQ_BASE_URL
    else:
        key, base = os.getenv("OPENAI_API_KEY"), None
    return openai.OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or base)


# --- Ejecución de la herramienta (común a ambos proveedores) ---

def _run_tool(tool_input: dict, allow_writes: bool, queries: list) -> tuple[str, bool]:
    sql = str(tool_input.get("sql", ""))
    entry = {"sql": sql, "purpose": str(tool_input.get("purpose", ""))}
    try:
        result = db.run_sql(sql, allow_writes=allow_writes)
        entry.update(result)
        content, is_error = json.dumps(result, ensure_ascii=False), False
    except Exception as e:  # el error vuelve al modelo para que corrija la consulta
        entry["error"] = str(e).strip()
        content, is_error = f"Error: {entry['error']}", True
    queries.append(entry)
    return content, is_error


def _history(history) -> list[dict]:
    return [
        {"role": m["role"], "content": str(m["content"])}
        for m in (history or [])[-10:]
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and m.get("content")
    ]


def answer(question: str, history: list[dict] | None = None, client=None, allow_writes: bool = True) -> dict:
    """Responde una pregunta. `history` son turnos previos [{role, content}] solo con texto."""
    system = SYSTEM_PROMPT.format(schema=db.describe_schema(), max_affected=db.MAX_AFFECTED)
    if not allow_writes:
        system += "\n- La app está en modo SOLO LECTURA: no intentes INSERT, UPDATE ni DELETE."
    if provider() == "anthropic":
        return _answer_anthropic(system, question, history, client, allow_writes)
    return _answer_openai(system, question, history, client or _openai_client(), allow_writes)


# --- Claude (Anthropic) ---

def _anthropic_kwargs(model: str) -> dict:
    kwargs = {"output_config": {"effort": os.getenv("ANTHROPIC_EFFORT", "medium")}}
    # Si el modelo rechaza la petición por seguridad, el servidor reintenta con el modelo recomendado.
    if model.startswith(("claude-opus-5", "claude-sonnet-5-5", "claude-fable")):
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    return kwargs


def _answer_anthropic(system, question, history, client, allow_writes) -> dict:
    import anthropic

    client = client or anthropic.Anthropic()
    model = model_name()
    messages = _history(history) + [{"role": "user", "content": question}]
    queries = []

    for _ in range(MAX_STEPS):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=ANTHROPIC_TOOLS,
            messages=messages,
            **_anthropic_kwargs(model),
        )
        if response.stop_reason == "refusal":
            return {"answer": "No puedo ayudar con esa petición.", "queries": queries}

        # Se devuelve el contenido completo (incluye bloques de thinking) tal cual.
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            return {"answer": text or "(sin respuesta)", "queries": queries}

        results = []
        for block in tool_uses:
            content, is_error = _run_tool(block.input, allow_writes, queries)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})

    return {"answer": "Llegué al límite de pasos sin terminar. Reformula la pregunta.", "queries": queries}


# --- APIs compatibles con OpenAI (Groq, OpenRouter, Gemini…) ---

def _answer_openai(system, question, history, client, allow_writes) -> dict:
    model = model_name()
    messages = [{"role": "system", "content": system}] + _history(history) + [{"role": "user", "content": question}]
    queries = []

    for _ in range(MAX_STEPS):
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, tools=OPENAI_TOOLS, tool_choice="auto",
                max_completion_tokens=4096, temperature=0.2,
            )
        except Exception as e:
            # Groq responde 400 "tool_use_failed" cuando el modelo genera una llamada mal formada:
            # se reintenta el paso en vez de fallar toda la respuesta.
            if "tool_use_failed" in str(e):
                continue
            raise
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            return {"answer": (message.content or "").strip() or "(sin respuesta)", "queries": queries}

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        })
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            if tc.function.name != TOOL_NAME or not isinstance(args, dict):
                content = "Error: llamada inválida; usa run_sql con un JSON {sql, purpose}."
            else:
                content, _ = _run_tool(args, allow_writes, queries)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})

    return {"answer": "Llegué al límite de pasos sin terminar. Reformula la pregunta.", "queries": queries}
