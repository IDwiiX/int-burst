#!/bin/bash
# simple_switch_CLI imports the thrift Python package, which is missing from
# the p4dev venv. Run it with the p4dev venv's interpreter (it has the bmv2
# CLI modules) plus thrift 0.16.0 from the repo .venv (same version as the
# thrift compiler bmv2 was built with).
REPO=$(cd "$(dirname "$0")/.." && pwd)
P4DEV_VENV=${P4DEV_VENV:-$HOME/p4dev-python-venv}
export PYTHONPATH="$REPO/.venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
exec "$P4DEV_VENV/bin/python" "$(command -v simple_switch_CLI)" "$@"
