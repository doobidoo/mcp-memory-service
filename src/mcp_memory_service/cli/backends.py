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

"""
Storage backends that the CLI options accept.

The same names as `SUPPORTED_BACKENDS` in `config/base.py`. They are written out
here because `lifecycle.py` must not import the config, which would load a `.env`
file. `tests/unit/test_cli_storage_backend.py` keeps the two lists equal.
"""

STORAGE_BACKENDS = ("sqlite_vec", "sqlite-vec", "cloudflare", "hybrid", "milvus")
