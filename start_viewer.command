#!/bin/bash
# Starts the viewer and opens it in the browser.
# Close this window or press ctrl C to stop the server.
cd "$(dirname "$0")" || exit 1
# the python of the project: a .venv in this folder or next to it, else python3
PY=python3
[ -x ../.venv/bin/python ] && PY=../.venv/bin/python
[ -x .venv/bin/python ] && PY=.venv/bin/python
# stop an older copy of the server that still holds port 8000
old=$(lsof -ti tcp:8000)
[ -n "$old" ] && kill $old && sleep 1
(sleep 4 && open "http://localhost:8000/viewer") &
exec "$PY" -m analysis_tool.server
