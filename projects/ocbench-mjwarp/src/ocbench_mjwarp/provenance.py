"""Record the installed simulator separately from its upstream task definitions."""

import json
import subprocess
from functools import cache
from importlib.metadata import distribution
from urllib.parse import unquote, urlparse

from .config import COMMIT


@cache
def simulator_source():
    package = distribution("ocbench")
    source = json.loads(package.read_text("direct_url.json") or "{}")
    result = {
        "version": package.version,
        "repository": source.get("url"),
        "revision": source.get("vcs_info", {}).get("commit_id"),
        "upstream_revision": COMMIT,
    }
    if source.get("dir_info", {}).get("editable"):
        path = unquote(urlparse(source["url"]).path)

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", path, *args], text=True, stderr=subprocess.DEVNULL
            ).strip()

        # Editable development must not masquerade as an immutable Git install.
        result.update(editable=True, path=path)
        try:
            result.update(
                revision=git("rev-parse", "HEAD"),
                repository=git("remote", "get-url", "origin"),
                dirty=bool(git("status", "--porcelain")),
            )
        except subprocess.CalledProcessError:
            result["revision"] = None
    return result
