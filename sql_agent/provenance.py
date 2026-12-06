"""Fingerprint the code and artifacts used by a local experiment."""

import hashlib
import importlib.metadata
import platform
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(tok, adapter=None):
    return dict(
        python=platform.python_version(),
        system=platform.platform(),
        seed=42,
        packages={
            p: importlib.metadata.version(p)
            for p in ("torch", "transformers", "peft", "trl")
        },
        chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        source_hashes={
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        adapter_sha256=digest(Path(adapter) / "adapter_model.safetensors")
        if adapter
        else None,
    )
