import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_google_genai.chat_models import GoogleRateLimitError
from pypdf.errors import PyPdfError

import db
from gemini_agent import ask
from import_data import upload_pdf

settings = dotenv_values(Path(__file__).with_name(".env"))

st.set_page_config(page_title="Enterprise assistant")
st.title("Enterprise assistant")
token = st.session_state.get("token", "")

if not db.DB.exists():
    st.info("Run the import command in README.md to set up the demo accounts and documents.")
    st.stop()

with db.connect() as conn:
    try:
        user = db.get_current_user(conn, token)
    except PermissionError:
        user = None

if not user:
    if token:
        st.session_state.clear()
    sign_in, sign_up = st.tabs(["Sign in", "Sign up"])
    with sign_in, st.form("login"):
        uid = st.text_input("User ID", placeholder="USR-001")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            token = db.login(uid, password)
            if token:
                st.session_state.token = token
                st.rerun()
            st.error("Sign-in failed. Check the credentials and account status.")
    with sign_up, st.form("signup"):
        name = st.text_input("Your name", max_chars=80)
        department = st.selectbox("Department", db.DEPARTMENTS)
        password = st.text_input("Choose a password", type="password", help="At least 8 characters.")
        st.caption("New accounts can read Public Internal documents in their chosen department.")
        if st.form_submit_button("Create account"):
            try:
                st.session_state.token = db.signup(name, department, password)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    st.stop()

with st.sidebar:
    st.subheader(user["name"])
    st.caption(f"{user['role']} · {user['scope']}")
    st.caption("Your sign-in ID · copy this for next time")
    st.code(user["id"], language=None)
    if st.button("Sign out"):
        with db.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token=?", (db.token_hash(token),))
        st.session_state.clear()
        st.rerun()

    with db.connect() as conn:
        access = db.chat_access(user)
        chats = dict(conn.execute("SELECT id,title FROM chats WHERE owner=? AND access=? ORDER BY id DESC", access))
        if st.button("New chat") or not chats:
            chat = conn.execute("INSERT INTO chats(owner,access) VALUES(?,?)", access).lastrowid
            st.session_state.chat = chat
            chats[chat] = "New chat"
    chat = st.selectbox("Your chats", chats.keys(), format_func=chats.get, key="chat")
    key = ""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        for value in (os.getenv(name), settings.get(name)):
            candidate = (value or "").strip()
            if candidate and not candidate.lower().startswith(("your_", "your-", "your ")):
                key = candidate
                break
        if key:
            break
    if not key:
        st.info("Enter your Gemini API key below to enable chat.")
        key = st.text_input("Gemini API key", type="password").strip()

    if db.is_admin(user):
        with st.expander("Add a PDF"), st.form("upload"):
            file = st.file_uploader("PDF", type=["pdf"])
            dept = st.selectbox("Department", db.DEPARTMENTS)
            level = st.selectbox("Sensitivity", db.LEVELS, index=1)
            if st.form_submit_button("Index PDF") and file:
                try:
                    upload_pdf(token, file, dept, level)
                    st.success("Indexed. You can ask about this PDF now.")
                except (ValueError, PermissionError, PyPdfError) as error:
                    st.error(str(error))

with db.connect() as conn:
    messages = db.history(conn, user, chat)
for message in messages:
    st.chat_message(message["role"]).text(message["text"])

if question := st.chat_input("Ask about a company policy", disabled=not key):
    st.chat_message("user").text(question)
    try:
        with st.spinner("Checking the records…"):
            ask(token, chat, question, key, model_name=os.getenv("GEMINI_MODEL") or settings.get("GEMINI_MODEL"))
    except PermissionError as error:
        st.error(str(error))
    except GoogleRateLimitError:
        st.warning("Gemini reached its request quota. Try again after the quota resets.")
    except Exception:
        st.error("The turn could not be completed. Check your Gemini key, model and quota, then retry.")
    else:
        st.rerun()
