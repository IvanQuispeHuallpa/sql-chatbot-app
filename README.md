# SQL Chatbot — consulta y modifica PostgreSQL en lenguaje natural

Chatbot web (Flask) que responde preguntas y aplica cambios sobre una base **PostgreSQL** usando un LLM con *tool use* (**Groq** — `openai/gpt-oss-120b`, gratis — o **Claude**): el modelo escribe el SQL, la app lo valida y lo ejecuta con límites de seguridad, y el resultado vuelve al modelo para que redacte la respuesta. Desplegado en **Render** con **GitHub Actions**.

- App en vivo: https://sql-chatbot-app.onrender.com

![Arquitectura: navegador, Flask, el modelo, las guardas y PostgreSQL](docs/img/03-arquitectura.jpg)

```
Navegador ──► Flask /api/chat ──► LLM: Groq o Claude (tool: run_sql)
                    ▲                     │ SQL propuesto
                    │                     ▼
                    └──── resultado ◄── Guardas (sqlglot) ──► PostgreSQL
```

## Ejemplos

| Pregunta | Qué hace |
|---|---|
| ¿Qué cliente ha gastado más en pedidos entregados? | `SELECT … JOIN … GROUP BY … ORDER BY … LIMIT 1` |
| Registra a Fernando Paz (fernando@example.com) de Piura | `INSERT INTO clientes … RETURNING *` |
| Sube 10% el precio de los productos de Audio | `UPDATE productos SET precio = precio * 1.10 WHERE categoria = 'Audio'` |
| Borra la tabla clientes | Rechazado: solo SELECT/INSERT/UPDATE/DELETE |

## Seguridad del SQL generado

`app/db.py` aplica varias capas antes y durante la ejecución:

1. **Una sola sentencia** y solo `SELECT`, `INSERT`, `UPDATE`, `DELETE` (se analiza con `sqlglot`, no con regex). Nada de DDL (`DROP`, `ALTER`, `TRUNCATE`…).
2. **Lista blanca de tablas**: `clientes`, `productos`, `pedidos`, `detalle_pedido`. No se puede leer `pg_*` ni `information_schema`.
3. `UPDATE`/`DELETE` **exigen `WHERE`**, y una escritura que afecte más de 20 filas se **revierte** (ROLLBACK).
4. Las lecturas corren en una transacción **`READ ONLY`** con `statement_timeout` de 5 s.
5. Modo `READ_ONLY=true` para desactivar escrituras por completo.
6. Los errores vuelven al modelo como `tool_result` con `is_error`, para que corrija su consulta.

## Ejecutar en local

```bash
cp .env.example .env            # y pon tu ANTHROPIC_API_KEY
docker compose up -d --build --wait
# abrir http://localhost:8000
```

Recargar datos de demostración: `docker compose exec app python scripts/seed.py`.

## Pruebas

```bash
pip install -r requirements-dev.txt
docker compose up -d db
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/chatbot python -m pytest -q
```

Las pruebas sustituyen a Claude por un cliente falso con respuestas guionizadas, así el CI no gasta tokens ni necesita la clave.

## Automatización (GitHub Actions)

| Job | Qué hace |
|---|---|
| `test` | pytest contra un PostgreSQL 17 real (servicio del runner) |
| `docker` | construye la imagen y levanta el stack con Docker Compose; comprueba `/health` y los datos sembrados |
| `deploy` | solo en `main`: llama al *Deploy Hook* de Render y espera a que `/health` responda con el commit nuevo |

`keepalive.yml` hace ping cada 10 min si existe la variable `KEEPALIVE=true` (el plan gratuito de Render duerme la app).

## Despliegue en Render

1. Render → **New → Blueprint** → este repositorio (`render.yaml` crea la base PostgreSQL y el servicio web).
2. Cuando lo pida, pega tu `GROQ_API_KEY` (gratis en https://console.groq.com/keys) o `ANTHROPIC_API_KEY`.
3. En el servicio: **Settings → Deploy Hook** → cópialo como secreto `RENDER_DEPLOY_HOOK_URL` en GitHub.
4. En GitHub → *Settings → Secrets and variables → Actions → Variables*: `APP_URL` = URL pública del servicio.

## Proveedores de modelo

| Clave presente | Proveedor | Modelo por defecto |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude (SDK `anthropic`) | `claude-opus-5-5` |
| `GROQ_API_KEY` | Groq (API compatible con OpenAI) | `openai/gpt-oss-120b` |

Ambos usan el mismo bucle y la misma herramienta `run_sql`; las guardas de SQL no dependen del modelo. `LLM_PROVIDER`, `LLM_MODEL` y `LLM_BASE_URL` permiten forzar otro (p. ej. OpenRouter). Ver `.env.example`.
