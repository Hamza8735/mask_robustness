"""Free check: is the Requesty key valid, and does Requesty serve the configured models under these ids?
Lists models only (GET /v1/models); makes no generation calls.

  python check_models.py [--search gemini]
"""
import argparse
import os

from openai import OpenAI

import env

ap = argparse.ArgumentParser()
ap.add_argument("--search", default=None, help="also list model ids containing this text")
a = ap.parse_args()
env.load_env()
client = OpenAI(base_url=os.environ["REQUESTY_BASE_URL"], api_key=os.environ["REQUESTY_API_KEY"])
ids = {m.id for m in client.models.list()}
print(f"key works; Requesty lists {len(ids)} models")
for role, name in [("subject + judge", env.SUBJECT_MODEL.split("openai-api/requesty/", 1)[1]),
                   ("text generator", env.GEN_MODEL), ("text checker", env.CHECK_MODEL)]:
    print(f"  {role:16s} {name:40s} {'available' if name in ids else 'NOT FOUND'}")
if a.search:
    for m in sorted(i for i in ids if a.search.lower() in i.lower()):
        print("   ", m)
