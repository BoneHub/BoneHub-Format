"""Where everything lives in a BoneHub-format database.

    <database>/
    ├── README.md, LICENSE.md, .gitattributes, .gitignore, upload.md     publish.write_hub_files
    ├── index/                                                            index.build_index
    ├── github-webpage/                                                   webpage.build_webpage
    ├── logs/
    └── ds-0001/                          a dataset, numbered within the database
        ├── dataset.json                  the dataset and the registry datasets it is made from (its sources)
        └── sub-000001/
            ├── subject.json
            └── scan-01/
                ├── scan.json             the scan: modality, age, weight, ...
                ├── image/
                │   └── image.nii.gz          + image.json
                ├── segmentation/
                │   ├── segmentation-01.nrrd  + segmentation-01.json
                │   └── segmentation-02.nrrd  + segmentation-02.json
                ├── mesh/
                │   └── mesh-01.zip       + mesh-01.json        <LABEL>.stl
                ├── nurbs/
                │   └── nurbs-01.zip      + nurbs-01.json       <LABEL>.iges, <LABEL>.step
                └── landmarks/
                    └── landmarks-01.zip  + landmarks-01.json   geometry.json, areas.nrrd, <LANDMARK>.stl

A folder's name is its ID. A dataset's number has no meaning outside its database: the registry datasets it was made
from are listed in its dataset.json. The data of a scan lie in a folder per kind, named by the kind; a folder of a kind
the scan has no data of does not exist. Every data file has a JSON file of the same name that says which source it
came from, under which license, its rater and session where the source has several, and (except the image) which
labels it holds. The files of one kind are numbered within the scan with two digits, as scans are (segmentation-01,
segmentation-02, ...), whatever their source; a scan has one image, which is not numbered. Meshes, NURBS surfaces and
landmarks are kept and published as zips only.
"""

import re
from pathlib import Path

DATASET_JSON = "dataset.json"
SUBJECT_JSON = "subject.json"
SCAN_JSON = "scan.json"
IMAGE_FILE = "image.nii.gz"
IMAGE_JSON = "image.json"
SEGMENTATION_SUFFIX = ".nrrd"
ZIP_SUFFIX = ".zip"

#: Kinds of per-label model files in a scan, with the file types each holds, published in zips (mesh-01.zip).
MODEL_KINDS: dict[str, tuple[str, ...]] = {
    "mesh": (".stl",),
    "nurbs": (".iges", ".step"),
}

#: Kinds whose data files are zips: the model kinds, and the landmarks (see landmarks.py).
ZIP_KINDS: tuple[str, ...] = (*MODEL_KINDS, "landmarks")

#: Kinds of numbered data files, which hold labels.
LABELED_KINDS: tuple[str, ...] = ("segmentation", *ZIP_KINDS)

#: Every kind of data file of a scan, each in the folder of its name (image/, segmentation/, ...), in this order.
DATA_KINDS: tuple[str, ...] = ("image", *LABELED_KINDS)

INDEX_DIR = "index"
LOGS_DIR = "logs"
WEBPAGE_DIR = "github-webpage"

#: The largest IDs the folder names hold (ds-NNNN, sub-NNNNNN, scan-NN).
MAX_DATASETS = 9999
MAX_SUBJECTS_PER_DATASET = 999999
MAX_SCANS_PER_SUBJECT = 99
MAX_FILES_PER_KIND = 99  # segmentation-01 .. segmentation-99

_DATASET_DIR = re.compile(r"ds-(\d{4})")
_SUBJECT_DIR = re.compile(r"sub-(\d{6})")
_SCAN_DIR = re.compile(r"scan-(\d{2})")
_SCAN_KEY = re.compile(r"ds-(\d{4})/sub-(\d{6})/scan-(\d{2})")
_NUMBERED = re.compile(r"(" + "|".join(LABELED_KINDS) + r")-(\d{2})(\.nrrd|\.zip|\.json)")


def _check_id(kind: str, value: int, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"A {kind} ID must be an integer from 1 to {maximum}, not {value!r}.")
    return value


def dataset_dir_name(dataset_id: int) -> str:
    return f"ds-{_check_id('dataset', dataset_id, MAX_DATASETS):04d}"


def subject_dir_name(subject_id: int) -> str:
    return f"sub-{_check_id('subject', subject_id, MAX_SUBJECTS_PER_DATASET):06d}"


def scan_dir_name(scan_id: int) -> str:
    return f"scan-{_check_id('scan', scan_id, MAX_SCANS_PER_SUBJECT):02d}"


def _parse(pattern: re.Pattern, name: str) -> int | None:
    match = pattern.fullmatch(name)
    return int(match.group(1)) if match and int(match.group(1)) > 0 else None


def parse_dataset_dir(name: str) -> int | None:
    """The dataset ID of a folder name such as 'ds-0001', or None if it is not one."""
    return _parse(_DATASET_DIR, name)


def parse_subject_dir(name: str) -> int | None:
    return _parse(_SUBJECT_DIR, name)


def parse_scan_dir(name: str) -> int | None:
    return _parse(_SCAN_DIR, name)


def dataset_path(root: Path, dataset_id: int) -> Path:
    return Path(root) / dataset_dir_name(dataset_id)


def subject_path(root: Path, dataset_id: int, subject_id: int) -> Path:
    return dataset_path(root, dataset_id) / subject_dir_name(subject_id)


def scan_path(root: Path, dataset_id: int, subject_id: int, scan_id: int) -> Path:
    return subject_path(root, dataset_id, subject_id) / scan_dir_name(scan_id)


def scan_key(dataset_id: int, subject_id: int, scan_id: int) -> str:
    """The path of a scan relative to the database's root folder, e.g. 'ds-0001/sub-000001/scan-01', which names it everywhere."""
    return f"{dataset_dir_name(dataset_id)}/{subject_dir_name(subject_id)}/{scan_dir_name(scan_id)}"


def parse_scan_key(key: str) -> tuple[int, int, int]:
    match = _SCAN_KEY.fullmatch(key)
    if not match:
        raise ValueError(f"'{key}' is not a scan path such as 'ds-0001/sub-000001/scan-01'.")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _check_kind(kind: str, kinds=DATA_KINDS) -> str:
    if kind not in kinds:
        raise ValueError(f"Unknown kind '{kind}'; the kinds are {list(kinds)}.")
    return kind


def _check_number(kind: str, number: int | None) -> int | None:
    if kind == "image":
        if number is not None:
            raise ValueError("A scan has one image, which is not numbered.")
        return None
    if type(number) is not int or not 1 <= number <= MAX_FILES_PER_KIND:
        raise ValueError(f"The {kind} files of a scan are numbered from 1 to {MAX_FILES_PER_KIND}, not {number!r}.")
    return number


def kind_folder(scan_folder: Path, kind: str) -> Path:
    """The folder of a scan that holds its data of a kind: image/, segmentation/, mesh/, nurbs/, landmarks/."""
    return Path(scan_folder) / _check_kind(kind)


def data_file(scan_folder: Path, kind: str, number: int | None = None) -> Path:
    """A data file of a scan: image/image.nii.gz, segmentation/segmentation-02.nrrd, mesh/mesh-01.zip,
    landmarks/landmarks-01.zip."""
    number = _check_number(_check_kind(kind), number)
    folder = kind_folder(scan_folder, kind)
    if kind == "image":
        return folder / IMAGE_FILE
    return folder / f"{kind}-{number:02d}{SEGMENTATION_SUFFIX if kind == 'segmentation' else ZIP_SUFFIX}"


def data_json(scan_folder: Path, kind: str, number: int | None = None) -> Path:
    """The JSON file that describes a data file: image/image.json, segmentation/segmentation-02.json, mesh/mesh-01.json."""
    number = _check_number(_check_kind(kind), number)
    return kind_folder(scan_folder, kind) / (IMAGE_JSON if kind == "image" else f"{kind}-{number:02d}.json")


def parse_kind_folder_entry(kind: str, name: str) -> tuple[int | None, str] | None:
    """What a file of a scan's folder of a kind is, from its name: (number, role), the role being 'data' (the data
    file: image.nii.gz, segmentation-01.nrrd, mesh-01.zip) or 'json' (its JSON file). The image has no number. None for
    any other name, and for a name of another kind."""
    _check_kind(kind)
    if kind == "image":
        return {IMAGE_FILE: (None, "data"), IMAGE_JSON: (None, "json")}.get(name)
    match = _NUMBERED.fullmatch(name)
    if match is None or match.group(1) != kind or int(match.group(2)) == 0:
        return None
    number, suffix = int(match.group(2)), match.group(3)
    if suffix == ".json":
        return number, "json"
    expected = SEGMENTATION_SUFFIX if kind == "segmentation" else ZIP_SUFFIX
    return (number, "data") if suffix == expected else None


def scan_entries(scan_folder: Path) -> list[tuple[str, int | None, str, Path]]:
    """(kind, number, role, path) of every data file and JSON file in the kind folders of a scan, in the order of the
    kinds and numbers; entries that are none of these are left out (validate reports them)."""
    found = []
    for kind in DATA_KINDS:
        folder = Path(scan_folder) / kind
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            parsed = parse_kind_folder_entry(kind, entry.name)
            if parsed is not None and entry.is_file():
                found.append((DATA_KINDS.index(kind), parsed[0] or 0, parsed[1], kind, entry))
    return [(kind, number or None, role, path) for _, number, role, kind, path in sorted(found)]


def numbers_of(scan_folder: Path, kind: str) -> list[int]:
    """The numbers of a scan's files of a kind (of a data file or its JSON file)."""
    return sorted({number for k, number, _, _ in scan_entries(scan_folder) if k == kind and number is not None})


def remove_empty_kind_folders(scan_folder: Path) -> None:
    """Delete the kind folders of a scan that hold nothing: a folder exists only for data."""
    for kind in DATA_KINDS:
        folder = Path(scan_folder) / kind
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
