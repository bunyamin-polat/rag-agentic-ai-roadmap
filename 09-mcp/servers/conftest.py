"""Pytest adds this folder to `sys.path`, so the tests can import the modules next to this file."""

import os
import tempfile

# The notes server creates its folder on import: keep it out of the repo during tests.
os.environ.setdefault("NOTES_DIR", tempfile.mkdtemp(prefix="notes-"))
