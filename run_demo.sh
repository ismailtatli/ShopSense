#!/bin/sh
# Always use the submitted project's pinned environment, even with Conda active.
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$project_dir"
if [ ! -x .venv/bin/python ]; then
    printf '%s\n' 'Project .venv is missing. Follow README.md setup with Python 3.13.9.' >&2
    exit 1
fi
exec .venv/bin/python -m streamlit run app/streamlit_app.py "$@"
