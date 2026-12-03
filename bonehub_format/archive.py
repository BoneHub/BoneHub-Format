"""The zips that hold a scan's per-label model files and its landmarks: mesh/mesh-01.zip, nurbs/nurbs-01.zip,
landmarks/landmarks-01.zip, ...

A model zip holds one file per label and file type (<LABEL>.stl; <LABEL>.iges, <LABEL>.step); a landmarks zip holds
geometry.json and the area files it names (see landmarks.py). The zips are the only copy: a scan keeps no unpacked
folders. The same files always give the same zip (fixed dates and attributes, files in name order).
"""

import os
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path

from . import layout
from .landmarks import AREAS_FILE, GEOMETRY_JSON, is_landmarks_file
from .metadata import check_label

#: Files the operating system leaves in folders; they are neither zipped nor reported.
_IGNORED = {"desktop.ini", "thumbs.db", ".ds_store"}
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def belongs_in(kind: str, name: str) -> bool:
    """Whether a file name belongs in a zip of a kind: <LABEL><suffix> of a model kind, or a landmarks file."""
    if kind == "landmarks":
        return is_landmarks_file(name)
    path = Path(name)
    if path.suffix.lower() not in layout.MODEL_KINDS[kind]:
        return False
    try:
        check_label(path.stem)
    except ValueError:
        return False
    return True


def _what(kind: str) -> str:
    if kind == "landmarks":
        return f"{GEOMETRY_JSON}, {AREAS_FILE} and <LANDMARK>.stl files"
    return f"<LABEL>{'/'.join(layout.MODEL_KINDS[kind])} files"


def check_names(kind: str, names, where) -> list[str]:
    """The names of the files of a zip of a kind, checked: each belongs in it, and a landmarks zip has geometry.json."""
    names = sorted(names)
    for name in names:
        if Path(name).name != name or not belongs_in(kind, name):
            raise ValueError(f"'{where}' holds '{name}', which does not belong in a {kind} zip; it holds only {_what(kind)}.")
    if kind == "landmarks" and names and GEOMETRY_JSON not in names:
        raise ValueError(f"The landmarks '{where}' have no {GEOMETRY_JSON}.")
    return names


def folder_files(folder: Path, kind: str) -> list[Path]:
    """The files of a folder that is to be zipped (e.g. where a converter's handler wrote meshes), checked."""
    entries = [e for e in sorted(Path(folder).iterdir()) if e.name.lower() not in _IGNORED]
    for entry in entries:
        if not entry.is_file():
            raise ValueError(f"'{entry}' is not a file; a {kind} zip holds only {_what(kind)}.")
    check_names(kind, [e.name for e in entries], folder)
    return entries


def zip_names(zip_path: Path, kind: str) -> list[str]:
    """The names of the files of a zip of a kind, checked (see check_names)."""
    with zipfile.ZipFile(zip_path) as archive:
        return check_names(kind, archive.namelist(), zip_path)


def read_zip(zip_path: Path, kind: str) -> dict[str, bytes]:
    """The files of a zip of a kind: name -> contents."""
    with zipfile.ZipFile(zip_path) as archive:
        return {name: archive.read(name) for name in check_names(kind, archive.namelist(), zip_path)}


def write_zip(zip_path: Path, kind: str, files: Mapping[str, Path | bytes]) -> bool:
    """Write a zip of a kind from its files (name -> a path to copy or the contents); return False, and leave no zip
    (deleting one that was there), when there are no files. The zip is replaced in one step."""
    zip_path = Path(zip_path)
    names = check_names(kind, files, zip_path)
    if not names:
        zip_path.unlink(missing_ok=True)
        return False
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=zip_path.parent, prefix=f".{zip_path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(temp_path, "w") as archive:
            for name in names:
                info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 0
                info.external_attr = 0
                content = files[name]
                with archive.open(info, "w") as target:
                    if isinstance(content, (bytes, bytearray)):
                        target.write(content)
                    else:
                        with open(content, "rb") as source:
                            while chunk := source.read(1 << 20):
                                target.write(chunk)
        os.replace(temp_path, zip_path)
    except BaseException:
        Path(temp_path).unlink(missing_ok=True)
        raise
    return True


def zip_folder(folder: Path, zip_path: Path, kind: str) -> bool:
    """Write a zip of a kind from the files of a folder (see write_zip); False, and no zip, if the folder is empty."""
    return write_zip(zip_path, kind, {f.name: f for f in folder_files(folder, kind)})
