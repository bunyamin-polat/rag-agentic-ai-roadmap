# pytest adds this folder to `sys.path` because this file exists here,
# so the tests can `import handbook_server`, `import notes_server`, and `import canteen_server`.
import os
import tempfile

# The notes server creates its folder on import: keep it out of the repo during tests.
os.environ.setdefault("NOTES_DIR", tempfile.mkdtemp(prefix="notes-"))
