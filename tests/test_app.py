"""Pruebas contra un PostgreSQL real (DATABASE_URL); el modelo se sustituye por un cliente falso."""
from types import SimpleNamespace as NS

import psycopg
import pytest

from app import db
from app.main import create_app


def _db_available() -> bool:
    try:
        with psycopg.connect(db.database_url(), connect_timeout=3):
            return True
    except psycopg.OperationalError:
        return False


needs_db = pytest.mark.skipif(not _db_available(), reason="PostgreSQL no disponible (DATABASE_URL)")


class FakeLLM:
    """Imita client.beta.messages.create devolviendo respuestas guionizadas."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def tool_call(sql, id_="t1"):
    return NS(stop_reason="tool_use", content=[
        NS(type="text", text="Consulto la base."),
        NS(type="tool_use", id=id_, name="run_sql", input={"sql": sql, "purpose": "test"}),
    ])


def final(text):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)])


# --- Validación de SQL (no necesita base de datos) ---

@pytest.mark.parametrize("sql", [
    "SELECT * FROM clientes",
    "WITH t AS (SELECT * FROM pedidos) SELECT count(*) FROM t",
    "SELECT c.nombre FROM clientes c JOIN pedidos p ON p.cliente_id = c.id",
])
def test_reads_allowed(sql):
    assert db.check_sql(sql) == "read"


@pytest.mark.parametrize("sql", [
    "INSERT INTO clientes (nombre, email, ciudad) VALUES ('X', 'x@x.com', 'Lima') RETURNING id",
    "UPDATE productos SET precio = precio * 1.1 WHERE categoria = 'Audio'",
    "DELETE FROM pedidos WHERE id = 5",
])
def test_writes_allowed(sql):
    assert db.check_sql(sql) == "write"


@pytest.mark.parametrize("sql, msg", [
    ("DROP TABLE clientes", "no permitido"),
    ("TRUNCATE pedidos", "no permitido"),
    ("ALTER TABLE clientes ADD COLUMN x int", "no permitido"),
    ("SELECT 1; DELETE FROM clientes WHERE id = 1", "una sentencia"),
    ("DELETE FROM clientes", "WHERE"),
    ("UPDATE productos SET stock = 0", "WHERE"),
    ("SELECT * FROM pg_shadow", "Tabla no permitida"),
    ("SELECT * FROM information_schema.tables", "Tabla no permitida"),
    ("SELECT * FROM clientes WHERE id IN (SELECT usesysid FROM pg_user)", "Tabla no permitida"),
])
def test_unsafe_sql_rejected(sql, msg):
    with pytest.raises(db.UnsafeSQL, match=msg):
        db.check_sql(sql)


# --- App + PostgreSQL ---

@pytest.fixture
def fresh_db():
    db.reset_db()


def make_client(llm, monkeypatch, read_only=False):
    monkeypatch.setenv("READ_ONLY", "true" if read_only else "false")
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    return create_app(llm_client=llm).test_client()


@needs_db
def test_health(fresh_db, monkeypatch):
    client = make_client(FakeLLM(), monkeypatch)
    assert client.get("/health").get_json()["db"] == "ok"
    assert "clientes(" in client.get("/api/schema").get_json()["schema"]


@needs_db
def test_chat_runs_query_and_answers(fresh_db, monkeypatch):
    llm = FakeLLM(tool_call("SELECT count(*) AS total FROM clientes"), final("Hay 5 clientes."))
    r = make_client(llm, monkeypatch).post("/api/chat", json={"message": "¿Cuántos clientes hay?"})
    data = r.get_json()
    assert r.status_code == 200
    assert data["answer"] == "Hay 5 clientes."
    assert data["queries"][0]["rows"] == [[5]]
    # El resultado de la herramienta vuelve al modelo en el segundo turno
    tool_result = llm.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and '"rows": [[5]]' in tool_result["content"]
    assert "clientes(" in llm.calls[0]["system"][0]["text"]


@needs_db
def test_chat_can_modify_data(fresh_db, monkeypatch):
    llm = FakeLLM(
        tool_call("UPDATE pedidos SET estado = 'enviado' WHERE id = 3 RETURNING id, estado"),
        final("Listo, el pedido 3 ahora está enviado."),
    )
    data = make_client(llm, monkeypatch).post("/api/chat", json={"message": "Marca el pedido 3 como enviado"}).get_json()
    assert data["queries"][0]["affected"] == 1
    assert db.run_sql("SELECT estado FROM pedidos WHERE id = 3")["rows"] == [["enviado"]]


@needs_db
def test_rejected_sql_is_reported_back_to_model(fresh_db, monkeypatch):
    llm = FakeLLM(tool_call("DROP TABLE clientes"), final("No puedo borrar tablas."))
    data = make_client(llm, monkeypatch).post("/api/chat", json={"message": "borra la tabla clientes"}).get_json()
    assert "no permitido" in data["queries"][0]["error"]
    assert llm.calls[1]["messages"][-1]["content"][0]["is_error"] is True
    assert db.run_sql("SELECT count(*) FROM clientes")["rows"] == [[5]]


@needs_db
def test_mass_write_is_rolled_back(fresh_db, monkeypatch):
    monkeypatch.setattr(db, "MAX_AFFECTED", 2)
    with pytest.raises(db.UnsafeSQL, match="Se revirtió"):
        db.run_sql("UPDATE productos SET stock = 0 WHERE stock > 0")
    assert db.run_sql("SELECT count(*) FROM productos WHERE stock = 0")["rows"] == [[0]]


@needs_db
def test_read_only_mode_blocks_writes(fresh_db, monkeypatch):
    llm = FakeLLM(tool_call("DELETE FROM pedidos WHERE id = 1"), final("Estoy en modo solo lectura."))
    data = make_client(llm, monkeypatch, read_only=True).post("/api/chat", json={"message": "borra el pedido 1"}).get_json()
    assert "solo lectura" in data["queries"][0]["error"]
    assert db.run_sql("SELECT count(*) FROM pedidos WHERE id = 1")["rows"] == [[1]]


@needs_db
def test_select_cannot_write_via_function(fresh_db):
    # Una lectura corre en una transacción READ ONLY: incluso un truco con CTE de escritura falla.
    with pytest.raises(Exception):
        db.run_sql("WITH d AS (DELETE FROM pedidos WHERE id = 1 RETURNING *) SELECT * FROM d")
    assert db.run_sql("SELECT count(*) FROM pedidos")["rows"] == [[6]]


@needs_db
def test_reset_requires_token(fresh_db, monkeypatch):
    client = make_client(FakeLLM(), monkeypatch)
    assert client.post("/api/reset").status_code == 403
    assert client.post("/api/reset", headers={"X-Admin-Token": "secret"}).status_code == 200


def test_empty_message_rejected(monkeypatch):
    assert make_client(FakeLLM(), monkeypatch).post("/api/chat", json={"message": " "}).status_code == 400
