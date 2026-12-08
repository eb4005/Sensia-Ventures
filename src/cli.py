"""Terminal version of the assistant (fallback if the web UI is unavailable).

Run:  python -m src.cli
Commands:  /refresh  reload data/raw   ·  /clear  clear filters   ·  /quit
"""
import json

from .assistant import Assistant
from .store import DataStore


def main():
    store = DataStore()
    asst = Assistant(store)
    print(f"Loaded {store.current.meta['rows']:,} rows, version {store.current.meta['snapshot_id']}. Model {asst.model}.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/quit":
            break
        if q == "/clear":
            asst.clear_context(); print("filters cleared"); continue
        if q == "/refresh":
            info = store.refresh()
            if info["changed"]:
                asst.note_refresh(info)
            print(info); continue
        out = asst.ask(q)
        for t in out["trace"]:
            print(f"\n  [tool] {t['tool']} {json.dumps(t['args'])}")
            print("  [data] " + json.dumps(t["result"], default=str)[:1500])
        print(f"\nassistant> {out['answer']}\n  (active filters: {out['context'] or 'none'})")


if __name__ == "__main__":
    main()
