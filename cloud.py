"""Public Streamlit entry point. Keep local dataset editing in app.py."""
import os
import runpy

os.environ["ROADMAP_PUBLIC"] = "1"
runpy.run_path("app.py", run_name="__main__")
