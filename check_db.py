import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine.url import make_url

load_dotenv()
url = os.getenv("AUTH_DB_URL")
if not url:
    raise SystemExit("AUTH_DB_URL is not set in .env")

u = make_url(url)
print(f"Trying {u.username}@{u.host}:{u.port}/{u.database} (password hidden)")

try:
    engine = create_engine(url, pool_pre_ping=True)
    with engine.connect() as conn:
        print("Connected. MySQL version:", conn.execute(text("SELECT VERSION()")).scalar())
        print("Current database:", conn.execute(text("SELECT DATABASE()")).scalar())
except Exception as e:
    print("FAILED:", type(e).__name__)
    print(str(e).split("\n")[0])