# Enterprise assistant

A Streamlit assistant that searches company records according to each user's access. The included dataset is used to initialize the local database.

## Setup

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and provide your own Gemini API key. Then import the included data and start the app:

```bash
python import_data.py Usecase.zip
streamlit run app.py --server.address 127.0.0.1
```

The first import prints the demo account passwords once. Save them securely. The embedding model downloads on first use. Open the URL printed by Streamlit. New users can also sign up and should save their generated user ID.

To reset a demo user's password, run `python import_data.py --set-password USR-005` and enter the new password when prompted. `USR-005` is the administrator.

The local database, vector index, virtual environment and `.env` are generated locally and excluded from version control. Treat the included dataset as confidential.
