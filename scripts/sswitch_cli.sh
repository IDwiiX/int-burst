#!/bin/bash
# simple_switch_CLI imports the thrift Python package, which is missing from
# the p4dev venv. Run it with the p4dev venv's interpreter (it has the bmv2
# CLI modules) plus thrift 0.16.0 from the repo .venv (same version as the
# thrift compiler bmv2 was built with).
REPO=$(cd "$(dirname "$0")/.." && pwd)
# Under sudo $HOME is /root, so find the venv in the invoking user's home.
user_home=$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)
P4DEV_VENV=${P4DEV_VENV:-$user_home/p4dev-python-venv}
if [ ! -x "$P4DEV_VENV/bin/python" ]; then
    echo "$0: no python in P4DEV_VENV=$P4DEV_VENV (set P4DEV_VENV)" >&2
    exit 1
fi
cli=$(command -v simple_switch_CLI) || { echo "$0: simple_switch_CLI not in PATH" >&2; exit 1; }
export PYTHONPATH="$REPO/.venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
exec "$P4DEV_VENV/bin/python" "$cli" "$@"
