"""Keep test suite completely isolated from the runtime ./data SQLite database."""

from __future__ import annotations

import os
import tempfile

_TEST_DB_DIR = tempfile.mkdtemp(prefix="vera_pytest_")
os.environ.setdefault("BOT_DB_PATH", os.path.join(_TEST_DB_DIR, "pytest_shared.db"))
os.environ["LLM_PROVIDER"] = "none"
os.environ["LLM_API_KEY"] = ""
