#!/bin/bash
# Double-click to start the judge demo. Needs no internet: everything is loaded from this laptop.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if curl -s -m 2 localhost:8791/api/demo >/dev/null; then open http://localhost:8791; exit 0; fi
( for i in $(seq 1 90); do curl -s -m 2 localhost:8791/api/demo >/dev/null && open http://localhost:8791 && break; sleep 1; done ) &
echo "Starting the demo. Leave this window open; close it to stop."
exec mad-pilot/.venv/bin/python mad-pilot/app.py 8791
