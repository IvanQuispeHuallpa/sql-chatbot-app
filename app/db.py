"""Acceso a PostgreSQL con barreras de seguridad para SQL generado por un LLM."""
import os
from decimal import Decimal
from datetime import date, datetime

import psycopg
import sqlglot
from sqlglot import exp

MAX_ROWS = 100          # filas devueltas al modelo / UI por consulta
MAX_AFFECTED = 20       # filas que una sola escritura puede modificar
TIMEOUT_MS = 5000

ALLOWED_TABLES = {"clientes", "productos", "pedidos", "detalle_pedido"}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clientes (
    id SERIAL PRIMARY KEY,
    nombre TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    ciudad TEXT NOT NULL,
    creado_en DATE NOT NULL DEFAULT CURRENT_DATE
);
CREATE TABLE IF NOT EXISTS productos (
    id SERIAL PRIMARY KEY,
    nombre TEXT NOT NULL,
    categoria TEXT NOT NULL,
    precio NUMERIC(10,2) NOT NULL CHECK (precio >= 0),
    stock INTEGER NOT NULL CHECK (stock >= 0)
);
CREATE TABLE IF NOT EXISTS pedidos (
    id SERIAL PRIMARY KEY,
    cliente_id INTEGER NOT NULL REFERENCES clientes(id) ON DELETE CASCADE,
    fecha DATE NOT NULL DEFAULT CURRENT_DATE,
    estado TEXT NOT NULL DEFAULT 'pendiente'
        CHECK (estado IN ('pendiente', 'enviado', 'entregado', 'cancelado'))
);
CREATE TABLE IF NOT EXISTS detalle_pedido (
    pedido_id INTEGER NOT NULL REFERENCES pedidos(id) ON DELETE CASCADE,
    producto_id INTEGER NOT NULL REFERENCES productos(id),
    cantidad INTEGER NOT NULL CHECK (cantidad > 0),
    precio_unitario NUMERIC(10,2) NOT NULL,
    PRIMARY KEY (pedido_id, producto_id)
);
"""

SEED_SQL = """
TRUNCATE detalle_pedido, pedidos, productos, clientes RESTART IDENTITY CASCADE;
INSERT INTO clientes (nombre, email, ciudad, creado_en) VALUES
 ('Ana Torres', 'ana@example.com', 'Lima', '2026-01-15'),
 ('Bruno Díaz', 'bruno@example.com', 'Arequipa', '2026-02-03'),
 ('Carla Rojas', 'carla@example.com', 'Cusco', '2026-03-21'),
 ('Diego Mendoza', 'diego@example.com', 'Lima', '2026-05-10'),
 ('Elena Quispe', 'elena@example.com', 'Tacna', '2026-07-02');
INSERT INTO productos (nombre, categoria, precio, stock) VALUES
 ('Laptop 14"', 'Computo', 3200.00, 8),
 ('Mouse inalámbrico', 'Accesorios', 45.90, 120),
 ('Teclado mecánico', 'Accesorios', 189.00, 35),
 ('Monitor 27"', 'Computo', 1150.00, 12),
 ('Audífonos Bluetooth', 'Audio', 230.00, 40),
 ('Disco SSD 1TB', 'Almacenamiento', 380.00, 25);
INSERT INTO pedidos (cliente_id, fecha, estado) VALUES
 (1, '2026-09-02', 'entregado'),
 (2, '2026-09-15', 'enviado'),
 (1, '2026-10-01', 'pendiente'),
 (3, '2026-10-12', 'entregado'),
 (4, '2026-11-05', 'cancelado'),
 (5, '2026-11-20', 'pendiente');
INSERT INTO detalle_pedido (pedido_id, producto_id, cantidad, precio_unitario) VALUES
 (1, 1, 1, 3200.00), (1, 2, 2, 45.90),
 (2, 3, 1, 189.00), (2, 5, 1, 230.00),
 (3, 6, 2, 380.00),
 (4, 4, 2, 1150.00), (4, 2, 1, 45.90),
 (5, 5, 1, 230.00),
 (6, 1, 1, 3200.00), (6, 3, 1, 189.00);
"""


class UnsafeSQL(ValueError):
    """La sentencia fue rechazada antes de llegar a la base de datos."""


def database_url() -> str:
    return os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/chatbot")


def connect():
    return psycopg.connect(database_url(), connect_timeout=10)


def init_db(seed_if_empty: bool = True) -> None:
    with connect() as conn:
        conn.execute(SCHEMA_SQL)
        empty = conn.execute("SELECT NOT EXISTS (SELECT 1 FROM clientes)").fetchone()[0]
        if seed_if_empty and empty:
            conn.execute(SEED_SQL)


def reset_db() -> None:
    with connect() as conn:
        conn.execute(SCHEMA_SQL)
        conn.execute(SEED_SQL)


def describe_schema() -> str:
    """Esquema real (columnas y tipos) para el prompt del modelo."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT table_name, column_name, data_type
               FROM information_schema.columns
               WHERE table_schema = 'public' AND table_name = ANY(%s)
               ORDER BY table_name, ordinal_position""",
            (sorted(ALLOWED_TABLES),),
        ).fetchall()
    tables: dict[str, list[str]] = {}
    for table, column, dtype in rows:
        tables.setdefault(table, []).append(f"{column} {dtype}")
    return "\n".join(f"{t}({', '.join(cols)})" for t, cols in sorted(tables.items()))


def check_sql(sql: str) -> str:
    """Valida la sentencia y devuelve su tipo: 'read' o 'write'. Lanza UnsafeSQL si no se permite."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"SQL inválido: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQL("Solo se permite una sentencia por llamada.")
    stmt = statements[0]

    if isinstance(stmt, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        kind = "read"
    elif isinstance(stmt, (exp.Insert, exp.Update, exp.Delete)):
        kind = "write"
    else:
        raise UnsafeSQL(f"Tipo de sentencia no permitido: {stmt.key.upper()}. Solo SELECT, INSERT, UPDATE y DELETE.")

    ctes = {c.alias_or_name.lower() for c in stmt.find_all(exp.CTE)}
    for table in stmt.find_all(exp.Table):
        name = table.name.lower()
        if name in ctes:
            continue
        if name not in ALLOWED_TABLES or (table.db and table.db.lower() != "public"):
            raise UnsafeSQL(f"Tabla no permitida: {table.sql()}")

    if isinstance(stmt, (exp.Update, exp.Delete)) and not stmt.args.get("where"):
        raise UnsafeSQL("UPDATE y DELETE necesitan una cláusula WHERE.")
    return kind


def _jsonable(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def run_sql(sql: str, allow_writes: bool = True) -> dict:
    """Ejecuta una sentencia validada en una transacción con límites."""
    kind = check_sql(sql)
    if kind == "write" and not allow_writes:
        raise UnsafeSQL("La app está en modo solo lectura.")

    with connect() as conn:
        with conn.transaction():
            if kind == "read":
                conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
            cur = conn.execute(sql)
            columns = [d.name for d in cur.description] if cur.description else []
            rows = [[_jsonable(v) for v in r] for r in cur.fetchmany(MAX_ROWS + 1)] if columns else []
            affected = cur.rowcount if kind == "write" else None
            if kind == "write" and affected > MAX_AFFECTED:
                # Al lanzar dentro de transaction() se hace ROLLBACK.
                raise UnsafeSQL(
                    f"La sentencia modificaría {affected} filas (máximo {MAX_AFFECTED}). Se revirtió."
                )

    return {
        "kind": kind,
        "columns": columns,
        "rows": rows[:MAX_ROWS],
        "truncated": len(rows) > MAX_ROWS,
        "affected": affected,
    }
