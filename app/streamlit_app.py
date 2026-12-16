"""Start the ShopSense dashboard directly from the extracted project."""

from pathlib import Path
import sys

# Support `python -m streamlit run app/streamlit_app.py` from a fresh ZIP
# extraction, even if the local package has not been installed in editable mode.
PROJECT_SRC = Path(__file__).resolve().parent.parent / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from shopsense.dashboard_final_en import main

main()
