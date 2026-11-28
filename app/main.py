import os
import time

from flask import Flask, jsonify, render_template, request

from . import agent, db

COMMIT = os.getenv("RENDER_GIT_COMMIT", os.getenv("GIT_COMMIT", "dev"))[:7]
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _llm_env_names() -> list[str]:
    """Nombres (nunca valores) de variables del modelo que tienen valor, para diagnosticar la configuración."""
    keys = ("GROQ", "ANTHROPIC", "OPENAI", "LLM")
    return sorted(repr(k) for k, v in os.environ.items() if v and any(p in k.upper() for p in keys))


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes")


def create_app(llm_client=None) -> Flask:
    app = Flask(__name__, template_folder="../templates")
    app.config["LLM_CLIENT"] = llm_client
    app.config["ALLOW_WRITES"] = not _flag("READ_ONLY", "false")
    app.config["MAX_QUESTION"] = 1000
    app.config["DB_READY"] = False

    def ensure_db():
        # Render levanta la app antes de que la BD esté lista: se inicializa en la primera petición.
        if not app.config["DB_READY"]:
            db.init_db()
            app.config["DB_READY"] = True

    @app.get("/")
    def index():
        return render_template("index.html", read_only=not app.config["ALLOW_WRITES"], model=agent.model_name())

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "commit": COMMIT}

    @app.get("/health")
    def health():
        ensure_db()
        with db.connect() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "db": "ok", "commit": COMMIT, "llm": agent.provider(), "model": agent.model_name(),
                "llm_configured": agent.configured(), "llm_env": _llm_env_names(), "started_at": STARTED_AT}

    @app.get("/api/schema")
    def schema():
        ensure_db()
        return {"schema": db.describe_schema()}

    @app.get("/api/tables/<name>")
    def table(name):
        ensure_db()
        if name not in db.ALLOWED_TABLES:
            return {"error": "tabla desconocida"}, 404
        return db.run_sql(f"SELECT * FROM {name} ORDER BY 1 LIMIT 100")

    @app.post("/api/chat")
    def chat():
        body = request.get_json(silent=True) or {}
        question = str(body.get("message", "")).strip()
        if not question:
            return {"error": "message es obligatorio"}, 400
        if len(question) > app.config["MAX_QUESTION"]:
            return {"error": "mensaje demasiado largo"}, 400
        history = body.get("history") if isinstance(body.get("history"), list) else []
        if app.config["LLM_CLIENT"] is None and not agent.configured():
            return {"error": "Falta configurar la clave del modelo (GROQ_API_KEY o ANTHROPIC_API_KEY)."}, 503
        ensure_db()
        started = time.monotonic()
        try:
            result = agent.answer(
                question, history, client=app.config["LLM_CLIENT"], allow_writes=app.config["ALLOW_WRITES"]
            )
        except Exception as e:  # p. ej. falta ANTHROPIC_API_KEY o error de la API
            app.logger.exception("chat failed")
            return {"error": f"No se pudo consultar al modelo: {type(e).__name__}"}, 502
        result["elapsed_s"] = round(time.monotonic() - started, 2)
        return jsonify(result)

    @app.post("/api/reset")
    def reset():
        token = os.getenv("ADMIN_TOKEN")
        if not token or request.headers.get("X-Admin-Token") != token:
            return {"error": "forbidden"}, 403
        db.reset_db()
        return {"reset": True}

    return app
