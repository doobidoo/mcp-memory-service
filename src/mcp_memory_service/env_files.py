# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Where the service looks for its own .env file.

Stdlib only and free of side effects: cli/lifecycle.py needs this list without
importing the config package, which loads the file into os.environ on import.
"""

import re
from pathlib import Path
from typing import List, Optional

# The file is untrusted: [ \t] keeps a match on one line, \s would backtrack over
# blank lines and take quadratic time.
_OWN_SETTING = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(?:MCP_|CLOUDFLARE_)", re.MULTILINE
)
_MAX_CHARS = 64 * 1024


def dotenv_candidates() -> List[Path]:
    """Return the locations of the service's own .env, highest priority first.

    The working directory is deliberately not one of them. MCP clients start the
    server in whatever project the user has open, so a .env there belongs to that
    project and must not configure this service. Every entry has to be absolute for
    the same reason: a relative path resolves against the working directory, and on
    POSIX that includes "C:/...".
    """
    here = Path(__file__)
    return [
        # Source checkout: <root>/src/mcp_memory_service/env_files.py
        here.parents[2] / ".env",
        *[p.parent / ".env" for p in here.parents if (p / "pyproject.toml").exists()],
        Path.home() / ".mcp-memory" / ".env",
    ]


def ignored_cwd_dotenv() -> Optional[Path]:
    """Return the working directory's .env if it holds our settings but is not read."""
    try:
        path = Path.cwd() / ".env"
        if not path.is_file():
            return None
        if any(c.exists() and path.samefile(c) for c in dotenv_candidates()):
            return None
        with path.open(encoding="utf-8", errors="replace") as f:
            text = f.read(_MAX_CHARS)
    except OSError:
        return None
    return path if _OWN_SETTING.search(text) else None
