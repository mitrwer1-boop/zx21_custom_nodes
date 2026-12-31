"""Local SQLite store. No credentials, provider URLs or reasoning traces."""
import json
import sqlite3
import time
from contextlib import contextmanager, closing
from pathlib import Path

LEGACY = Path(__file__).with_name("openai_compatible_history.txt")
LIMIT = 1000


@contextmanager
def connect(source=None):
    source = source or LEGACY
    with closing(sqlite3.connect(source.with_suffix(".sqlite3"), timeout=5)) as db:
        db.row_factory = sqlite3.Row
        with db:
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("PRAGMA user_version").fetchone()[0]:
                    db.execute("""CREATE TABLE turns(
                        id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
                        prompt TEXT, response TEXT, model TEXT DEFAULT '',
                        input_tokens INTEGER, output_tokens INTEGER, reasoning_tokens INTEGER,
                        seconds REAL, favorite INTEGER NOT NULL DEFAULT 0)""")
                    db.execute("""CREATE TABLE catalog(
                        scope TEXT PRIMARY KEY, saved REAL, payload TEXT)""")
                    if source.exists():
                        try:
                            old = json.loads(source.read_text(encoding="utf-8-sig"))
                        except (ValueError, OSError) as error:
                            print(f"[zx21] Cannot import old history: {error}")
                            old = []
                        if isinstance(old, list):
                            db.executemany("INSERT INTO turns(timestamp,prompt,response) VALUES(?,?,?)",
                                           [(str(item.get("timestamp", "")), str(item.get("prompt", "")),
                                             str(item.get("response", "")))
                                            for item in old[-LIMIT:] if isinstance(item, dict)])
                    db.execute("PRAGMA user_version = 1")
            yield db


def save(source, prompt, response, model, usage, seconds):
    details = usage.get("completion_tokens_details") or {}
    with connect(source) as db:
        db.execute("""INSERT INTO turns(timestamp,prompt,response,model,input_tokens,
                    output_tokens,reasoning_tokens,seconds) VALUES(?,?,?,?,?,?,?,?)""",
                   (time.strftime("%Y-%m-%d %H:%M:%S"), prompt, response, model,
                    usage.get("prompt_tokens"), usage.get("completion_tokens"),
                    details.get("reasoning_tokens", usage.get("reasoning_tokens")), seconds))
        db.execute("""DELETE FROM turns WHERE id IN
            (SELECT id FROM turns ORDER BY favorite DESC, id DESC LIMIT -1 OFFSET ?)
            AND favorite=0""", (LIMIT,))


def latest(source=None):
    with connect(source) as db:
        rows = db.execute("SELECT timestamp,prompt,response FROM turns ORDER BY id DESC LIMIT 5")
        return list(reversed([dict(row) for row in rows]))


def browse(params):
    with connect() as db:
        if "id" in params:
            row = db.execute("SELECT * FROM turns WHERE id=?", (int(params["id"]),)).fetchone()
            return {"item": dict(row) if row else None}
        where, args = [], []
        if params.get("q"):
            db.create_function("fold", 1, str.casefold)
            where.append("(instr(fold(prompt),?) OR instr(fold(response),?))")
            args.extend([params["q"].casefold()] * 2)
        for key, clause in (("model", "model=?"), ("from", "substr(timestamp,1,10)>=?"),
                            ("to", "substr(timestamp,1,10)<=?")):
            if params.get(key):
                where.append(clause)
                args.append(params[key])
        if params.get("star") == "1":
            where.append("favorite=1")
        sql = "SELECT id,timestamp,model,favorite,substr(prompt,1,120) AS preview FROM turns"
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = db.execute(sql + " ORDER BY id DESC", args)
        return {"items": [dict(r) for r in rows],
                "models": [r[0] for r in db.execute(
                    "SELECT DISTINCT model FROM turns WHERE model!='' ORDER BY model")]}


def change(body):
    if not isinstance(body, dict) or type(body.get("id")) is not int:
        raise ValueError("Invalid record")
    with connect() as db:
        if body.get("action") == "delete":
            result = db.execute("DELETE FROM turns WHERE id=?", (body["id"],))
        elif body.get("action") == "favorite" and type(body.get("value")) is bool:
            result = db.execute("UPDATE turns SET favorite=? WHERE id=?", (body["value"], body["id"]))
        else:
            raise ValueError("Invalid operation")
        return {"ok": bool(result.rowcount)}


def recent():
    with connect() as db:
        return [r[0] for r in db.execute("""SELECT model FROM turns WHERE model!=''
                GROUP BY model ORDER BY max(id) DESC LIMIT 10""")]


def catalog(scope, payload=None):
    with connect() as db:
        if payload is not None:
            db.execute("INSERT OR REPLACE INTO catalog VALUES(?,?,?)",
                       (scope, time.time(), json.dumps(payload)))
            db.execute("""DELETE FROM catalog WHERE scope IN
                (SELECT scope FROM catalog ORDER BY saved DESC LIMIT -1 OFFSET 32)""")
            return
        row = db.execute("SELECT saved,payload FROM catalog WHERE scope=?", (scope,)).fetchone()
        if row:
            return row[0], json.loads(row[1])
