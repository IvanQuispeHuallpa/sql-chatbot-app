"""Bucle de tool use con Claude: lenguaje natural -> SQL -> respuesta."""
import json
import os

import anthropic

from . import db

MAX_STEPS = 8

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

TOOLS = [
    {
        "name": "run_sql",
        "description": (
            "Ejecuta UNA sentencia SQL de PostgreSQL (SELECT, INSERT, UPDATE o DELETE) sobre las "
            "tablas de la tienda y devuelve columnas y filas (máx. 100) o filas afectadas."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "La sentencia SQL a ejecutar."},
                "purpose": {"type": "string", "description": "Para qué sirve esta consulta, en pocas palabras."},
            },
            "required": ["sql", "purpose"],
            "additionalProperties": False,
        },
        "strict": True,
    }
]


def _model() -> str:
    return os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")


def _request_kwargs(model: str) -> dict:
    kwargs = {"output_config": {"effort": os.getenv("ANTHROPIC_EFFORT", "medium")}}
    # Si el modelo rechaza la petición por seguridad, el servidor reintenta con el modelo recomendado.
    if model.startswith(("claude-opus-5", "claude-sonnet-5-5", "claude-fable")):
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    return kwargs


def answer(question: str, history: list[dict] | None = None, client=None, allow_writes: bool = True) -> dict:
    """Responde una pregunta. `history` son turnos previos [{role, content}] solo con texto."""
    client = client or anthropic.Anthropic()
    model = _model()
    system = SYSTEM_PROMPT.format(schema=db.describe_schema(), max_affected=db.MAX_AFFECTED)
    if not allow_writes:
        system += "\n- La app está en modo SOLO LECTURA: no intentes INSERT, UPDATE ni DELETE."

    messages = [
        {"role": m["role"], "content": str(m["content"])}
        for m in (history or [])[-10:]
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    messages.append({"role": "user", "content": question})
    queries = []

    for _ in range(MAX_STEPS):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS,
            messages=messages,
            **_request_kwargs(model),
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
            sql = block.input.get("sql", "")
            entry = {"sql": sql, "purpose": block.input.get("purpose", "")}
            try:
                result = db.run_sql(sql, allow_writes=allow_writes)
                entry.update(result)
                content, is_error = json.dumps(result, ensure_ascii=False), False
            except Exception as e:  # el error vuelve al modelo para que corrija la consulta
                entry["error"] = str(e).strip()
                content, is_error = f"Error: {entry['error']}", True
            queries.append(entry)
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error}
            )
        messages.append({"role": "user", "content": results})

    return {"answer": "Llegué al límite de pasos sin terminar. Reformula la pregunta.", "queries": queries}
