"""Read only requested configuration and source files. Never extract or execute a ZIP."""
import json
import zipfile
from pathlib import Path, PurePosixPath
import yaml

CONFIGS = {".yaml", ".yml", ".json"}


class Export:
    def __init__(self, source):
        self.base = Path(source).resolve()
        self.archive = None
        if self.base.is_dir():
            self.names = [p.relative_to(self.base).as_posix() for p in self.base.rglob("*")
                          if p.is_file() and p.suffix.lower() in CONFIGS]
        else:
            self.archive = zipfile.ZipFile(self.base)
            self.names = [n for n in self.archive.namelist() if not n.endswith("/")]
            if len(self.names) != len(set(self.names)):
                self.close()
                raise ValueError("ZIP contains duplicate paths")
        roots = [PurePosixPath(n).parent for n in self.names if PurePosixPath(n).name
                 in ("app.json", "app.yaml", "app.yml") and "__MACOSX" not in n.split("/")]
        if len(roots) != 1:
            self.close()
            raise ValueError("Expected exactly one app.json or app.yaml in the export")
        self.root = roots[0]

    def close(self):
        if self.archive:
            self.archive.close()

    def text(self, relative):
        ref = PurePosixPath(relative)
        if ref.is_absolute() or ".." in ref.parts or "\\" in str(ref):
            raise ValueError(f"Invalid export-relative path: {relative}")
        full = self.root / ref
        if self.archive:
            info = self.archive.getinfo(str(full))
            if info.file_size > 16 * 1024 * 1024:
                raise ValueError(f"Configuration member too large: {relative}")
            return self.archive.read(info).decode("utf-8-sig")
        location = (self.base / full).resolve()
        if not location.is_relative_to((self.base / self.root).resolve()):
            raise ValueError(f"Path outside export: {relative}")
        return location.read_text(encoding="utf-8-sig")

    def resources(self, folder):
        for n in sorted(self.names):
            p = PurePosixPath(n)
            if not p.is_relative_to(self.root) or p.suffix.lower() not in CONFIGS:
                continue
            rel = p.relative_to(self.root)
            if folder is None:
                match = len(rel.parts) == 1 and rel.stem == "app"
            else:
                match = len(rel.parts) in (2, 3) and rel.parts[0] == folder
            if match:
                raw = self.text(rel)
                data = json.loads(raw) if rel.suffix == ".json" else yaml.safe_load(raw)
                if not isinstance(data, dict) or not data.get("displayName"):
                    raise ValueError(f"Missing displayName in {rel}")
                yield data

    def body(self, field, suffixes):
        if not field:
            return ""
        # Resource references are export-root relative. Also accept inline REST text.
        if isinstance(field, str) and "\n" not in field and field.strip().endswith(suffixes):
            return self.text(field.strip())
        return field
