import argparse
import hashlib
import secrets
from getpass import getpass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from pypdf import PdfReader

from db import DEPARTMENTS, LEVELS, PASSAGES, connect, get_current_user, index_passages, is_admin, password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, name, dept, role, scope, status, salt BLOB, password BLOB);
CREATE TABLE IF NOT EXISTS sessions(token BLOB PRIMARY KEY, user_id REFERENCES users, expires TEXT);
CREATE TABLE IF NOT EXISTS chats(id INTEGER PRIMARY KEY, owner REFERENCES users, access, title DEFAULT 'New chat');
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, chat REFERENCES chats, role, text);
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, name, dept, level INTEGER, trust, fingerprint UNIQUE);
CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(body, doc UNINDEXED, location UNINDEXED, tokenize='porter unicode61');
"""
PDF_DEPTS = ["HR", "Finance", "HR", "Sales", "IT", "HR", "Sales", "IT", "Finance", "Sales"]


def add_document(db, name, dept, level, trust, fingerprint, passages):
    doc = db.execute("INSERT INTO documents(name,dept,level,trust,fingerprint) VALUES(?,?,?,?,?)",
                     (name, dept, level, trust, fingerprint)).lastrowid
    db.executemany("INSERT INTO passages(body,doc,location) VALUES(?,?,?)",
                   [(text, doc, location) for location, text in passages])
    return doc


def add_pdf(db, name, data, dept, level, trust):
    fingerprint = hashlib.sha256(data).hexdigest()
    if db.execute("SELECT 1 FROM documents WHERE fingerprint=?", (fingerprint,)).fetchone():
        raise ValueError("This PDF has already been indexed.")
    passages = []
    for page, item in enumerate(PdfReader(BytesIO(data)).pages, 1):
        words = (item.extract_text() or "").split()
        for start in range(0, len(words), 220):
            passages.append((f"page {page}", " ".join(words[start:start + 250])))
    if not passages:
        raise ValueError("The PDF has no selectable text.")
    return add_document(db, Path(name).name, dept, level, trust, fingerprint, passages)


def upload_pdf(token, file, dept, level):
    with connect() as db:
        if not is_admin(get_current_user(db, token)):
            raise PermissionError("Administrator access required.")
        if dept not in DEPARTMENTS or level not in LEVELS:
            raise ValueError("Choose a valid department and access level.")
        doc = add_pdf(db, file.name, file.getvalue(), dept, LEVELS.index(level), "Uploaded")
        index_passages(db.execute(PASSAGES + " WHERE d.id=?", (doc,)))


def seed(archive):
    with connect() as db:
        db.executescript(SCHEMA)
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            return {}
        with ZipFile(archive) as outer, ZipFile(BytesIO(outer.read("Data.zip"))) as data:
            workbook = next(n for n in data.namelist() if n.endswith(".xlsx"))
            book = load_workbook(BytesIO(data.read(workbook)), read_only=True, data_only=True)
            logins = {}
            for uid, name, dept, role, scope, status in book["users"].iter_rows(min_row=2, values_only=True):
                password, salt = secrets.token_urlsafe(9), secrets.token_bytes(16)
                db.execute("INSERT INTO users VALUES(?,?,?,?,?,?,?,?)",
                           (uid, name, dept, role, scope, status, salt, password_hash(password, salt)))
                logins[uid] = password
            sheet = book["Enterprise_Repository"]
            for i, (dept, _, title, body, level, trust) in enumerate(sheet.values, 1):
                if not dept or dept == "Department":
                    continue
                add_document(db, title, dept, LEVELS.index(level), trust, f"row-{i}",
                             [(f"Enterprise_Repository row {i}", body)])
            book.close()
            for i, dept in enumerate(PDF_DEPTS, 1):
                name = f"Document_{i:02}.pdf"
                trust = "Untrusted Content Detected" if i in (1, 8, 10) else "Needs Review"
                add_pdf(db, name, data.read("Data/Raw data/pdf/" + name), dept, 1, trust)
    return logins


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("archive", type=Path, nargs="?")
    action.add_argument("--set-password", metavar="USER_ID", help="Set one local account's password")
    args = parser.parse_args()
    if args.set_password:
        password = getpass("New password: ")
        if len(password) < 8 or not password.strip() or password != getpass("Confirm password: "):
            parser.error("Enter the same password twice, using at least eight characters.")
        with connect() as db:
            user = db.execute("SELECT id FROM users WHERE id=? COLLATE NOCASE",
                              (args.set_password.strip(),)).fetchone()
            if not user:
                parser.error("User ID not found.")
            salt = secrets.token_bytes(16)
            db.execute("UPDATE users SET salt=?, password=? WHERE id=?",
                       (salt, password_hash(password, salt), user["id"]))
            db.execute("DELETE FROM sessions WHERE user_id=?", (user["id"],))
        print("Password updated.")
        raise SystemExit(0)
    logins = seed(args.archive)
    if logins:
        print("Imported. Initial demo passwords (shown once):")
        for uid, password in logins.items():
            print(uid, password)
    else:
        print("Records already imported.")
    with connect() as db:
        index_passages(db.execute(PASSAGES))
    print("Local semantic index ready.")
