#!/bin/bash
# Starts the viewer and opens it in the browser.
# Close this window or press ctrl C to stop the server.
cd "$(dirname "$0")" || exit 1
PY=../.venv/bin/python
[ -x "$PY" ] || PY=python3
# stop an older copy of the server that still holds port 8000
old=$(lsof -ti tcp:8000)
[ -n "$old" ] && kill $old && sleep 1
(sleep 4 && open "http://localhost:8000/viewer") &
exec "$PY" server.py
