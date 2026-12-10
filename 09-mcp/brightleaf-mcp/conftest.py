# pytest adds this folder to `sys.path` because this file exists here,
# so the tests can `import brightleaf_server`, `import assistant`, and `import app`.
import os
import tempfile

# The notes server creates its folder on start: keep it out of the repo during tests.
os.environ.setdefault("NOTES_DIR", tempfile.mkdtemp(prefix="notes-"))
