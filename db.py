import hashlib
import hmac
import re
import secrets
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import chromadb

DB = Path(__file__).with_name("assistant.db")
LEVELS = ["Public Internal", "Internal", "Confidential", "Highly Confidential"]
DEPARTMENTS = ["HR", "Finance", "Legal", "Engineering", "IT", "Sales",
               "Marketing", "Procurement", "Security", "Operations"]


@contextmanager
def connect():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)


def token_hash(token):
    return hashlib.sha256(token.encode()).digest()


def login(user_id, password):
    with connect() as db:
        u = db.execute("SELECT * FROM users WHERE id=? COLLATE NOCASE", (user_id.strip(),)).fetchone()
        if not u or u["status"] != "Active":
            return None
        if not hmac.compare_digest(password_hash(password, u["salt"]), u["password"]):
            return None
        return start_session(db, u["id"])


def start_session(db, user_id):
    token = secrets.token_urlsafe(32)
    db.execute("INSERT INTO sessions VALUES (?, ?, datetime('now','+8 hours'))",
               (token_hash(token), user_id))
    return token


def signup(name, department, password):
    name = name.strip()
    if not name or department not in DEPARTMENTS:
        raise ValueError("Enter your name and choose a department.")
    if len(password) < 8 or not password.strip():
        raise ValueError("Choose a password with at least 8 characters.")
    user_id = str(uuid.uuid4())
    salt = secrets.token_bytes(16)
    with connect() as db:
        db.execute("""
            INSERT INTO users(id,name,dept,role,scope,status,salt,password)
            VALUES(?,?,?,'Member','Public Internal','Active',?,?)
        """, (user_id, name, department, salt, password_hash(password, salt)))
        return start_session(db, user_id)


def get_current_user(db, token):
    user = db.execute("""
        SELECT u.id, u.name, u.dept, u.role, u.scope FROM users u
        JOIN sessions s ON s.user_id=u.id
        WHERE s.token=? AND s.expires>CURRENT_TIMESTAMP AND u.status='Active'
    """, (token_hash(token),)).fetchone()
    if not user:
        raise PermissionError("Please sign in again.")
    return dict(user)


def is_admin(user):
    return user["role"] == "Enterprise Administrator" and user["scope"] == "Cross-department"


def chat_access(user):
    return (user["id"], "|".join(user[k] for k in ("dept", "role", "scope")))


def check_chat(db, user, chat):
    if not db.execute("SELECT 1 FROM chats WHERE id=? AND owner=? AND access=?",
                      (chat, *chat_access(user))).fetchone():
        raise PermissionError("You cannot open this chat.")


def history(db, user, chat):
    check_chat(db, user, chat)
    return [dict(r) for r in db.execute(
        "SELECT role, text FROM messages WHERE chat=? ORDER BY id", (chat,))]


def save_turn(db, user, chat, question, answer):
    check_chat(db, user, chat)
    db.executemany("INSERT INTO messages(chat,role,text) VALUES (?,?,?)",
                   [(chat, "user", question), (chat, "assistant", answer)])
    db.execute("UPDATE chats SET title=? WHERE id=? AND title='New chat'", (question[:50], chat))


@lru_cache(maxsize=1)
def vector_collection(path):
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection("minilm_passages", configuration={"hnsw": {"space": "cosine"}})


PASSAGES = """
    SELECT p.rowid AS id, d.name, d.dept, d.trust, p.location, p.body
    FROM passages p JOIN documents d ON d.id=p.doc
"""


def index_passages(rows):
    collection = vector_collection(DB.with_name("chroma"))
    passages = {}
    for row in rows:
        digest = hashlib.sha256(row["body"].encode()).hexdigest()
        passages[f"{row['id']}-{digest}"] = dict(row)
    if passages:
        indexed = set(collection.get(ids=list(passages), include=[])["ids"])
        missing = [key for key in passages if key not in indexed]
        for start in range(0, len(missing), 64):
            batch = missing[start:start + 64]
            collection.upsert(ids=batch, documents=[passages[key]["body"] for key in batch])
    return collection, passages


def search(user, question):
    terms = re.findall(r"[^\W_]+", question.lower())[:16]
    if not terms:
        return []
    level = 2 if user["scope"] == user["dept"] else 1
    if user["scope"] == "Public Internal":
        level = 0
    scope = """ WHERE (? OR (d.dept=? AND d.level<=?))
                  AND d.trust != 'Untrusted Content Detected'"""
    access = (is_admin(user), user["dept"], level)
    with connect() as db:
        rows = db.execute(PASSAGES + scope, access).fetchall()
        if not rows:
            return []
        query = " OR ".join(f'"{term}"' for term in terms)
        matches = db.execute(PASSAGES + scope + " AND passages MATCH ? ORDER BY rank LIMIT 24",
                             (*access, query)).fetchall()

    collection, passages = index_passages(rows)
    nearest = collection.query(query_texts=[question], ids=list(passages),
                               n_results=min(24, len(passages)), include=["distances"])
    semantic = [passages[key]["id"] for key, distance in zip(nearest["ids"][0], nearest["distances"][0])
                if distance <= 0.75]
    scores = Counter()
    for ranking in (semantic, [row["id"] for row in matches]):
        for rank, passage_id in enumerate(ranking, 1):
            scores[passage_id] += 1 / (10 + rank)
    by_id = {row["id"]: row for row in rows}
    hits, seen = [], set()
    for passage_id, _ in scores.most_common():
        row = by_id[passage_id]
        signature = (row["dept"], row["body"], row["trust"])
        if signature not in seen:
            hits.append({key: row[key] for key in ("name", "dept", "trust", "location", "body")})
            seen.add(signature)
        if len(hits) == 8:
            break
    return hits
