"""Fail if any file staged or tracked by git could expose a student.

Usage (from anywhere inside the repository):
    python scripts/check_private.py                  check every file in the git index
    python scripts/check_private.py --message FILE   check a commit message

What is blocked:
  * any part of a student's name, as a whole word, in a file or in its path;
  * two neighbouring parts of one student's name run together, as in a username;
  * image, video, archive, database, model and embedding files, by extension or by content;
  * any other file that is not plain text, because it cannot be checked for names;
  * text files that embed an image, such as notebooks with output.

Names are read at run time from the two photo folders, so none is stored here, and a match is
reported by file and line only. If the names cannot be read, the check fails instead of passing.

One name part alone can also be an ordinary word or a cited author. After a person has looked at
such a line, add "<path><TAB><SHA-256 of the line>" to configs/name_exceptions.txt. An exception
never excuses two parts of the same student's name on one line.

Limits: spellings that differ from the folder names are not recognised, faces cannot be
recognised inside other content, and `git commit --no-verify` skips the hook.

Exit codes: 0 clean, 1 private data found, 2 the check itself could not run.
"""

import argparse
import hashlib
import re
import subprocess
import sys
import unicodedata
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

ARABIC_NAMES = Path("Smart_Attendence_System/images")
ENGLISH_NAMES = Path("../Smart_Attendence_System/SMS_code/data/images")
EXCEPTIONS = "configs/name_exceptions.txt"

BLOCKED = {
    "image": "jpg jpeg jpe jfif png gif bmp tif tiff webp heic heif avif ico svg psd raw",
    "video": "mp4 avi mov mkv webm wmv m4v mpg mpeg 3gp flv",
    "archive": "zip 7z rar tar gz tgz bz2 xz zst whl",
    "database": "db db3 sqlite sqlite3 mdb accdb",
    "model or embedding": "h5 hdf5 keras pb pt pth ckpt onnx safetensors tflite npy npz pkl pickle "
    "joblib mat parquet feather arrow bin caffemodel weights",
}
BLOCKED_BY_EXTENSION = {"." + e: kind for kind, exts in BLOCKED.items() for e in exts.split()}

MAGIC = [
    (0, b"\xff\xd8\xff", "image"),
    (0, b"\x89PNG", "image"),
    (0, b"GIF8", "image"),
    (0, b"BM", "image"),
    (0, b"II*\x00", "image"),
    (0, b"MM\x00*", "image"),
    (8, b"WEBP", "image"),
    (4, b"ftyp", "image or video"),
    (8, b"AVI ", "video"),
    (0, b"\x1aE\xdf\xa3", "video"),
    (0, b"PK\x03\x04", "archive or model"),
    (0, b"\x1f\x8b", "archive"),
    (0, b"7z\xbc\xaf", "archive"),
    (0, b"Rar!", "archive"),
    (0, b"SQLite format 3", "database"),
    (0, b"\x89HDF", "model or embedding"),
    (0, b"\x93NUMPY", "model or embedding"),
]
EMBEDDED_IMAGE = re.compile(r"data:image/|\"image/(png|jpe?g|gif|webp|svg)", re.IGNORECASE)
ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
WORD = re.compile(r"[^\W\d_]+")
# A SHA-1, SHA-256 or SHA-512 value. Its digits split it into short runs that can match a name by chance.
HASH = re.compile(r"(?<![0-9A-Za-z])(?:[0-9a-f]{128}|[0-9a-f]{64}|[0-9a-f]{40})(?![0-9A-Za-z])")
ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ـ": None})


class CheckError(Exception):
    """The check could not run. The message must never contain a name."""


def words(text):
    """Split text into comparable words, ignoring case, accents and Arabic spelling variants."""
    text = HASH.sub(" ", text)
    text = ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
    if "%" in text:
        text = unquote(text, errors="replace")
    text = CAMEL.sub(" ", unicodedata.normalize("NFKD", text.translate(ARABIC_FOLD)))
    text = "".join(c for c in text if not unicodedata.combining(c)).translate(ARABIC_FOLD)
    return WORD.findall(text.casefold())


def load_names(root):
    lists = []
    for label, folder in (("Arabic", ARABIC_NAMES), ("English", ENGLISH_NAMES)):
        try:
            names = [tuple(words(p.name)) for p in (root / folder).iterdir() if p.is_dir()]
        except OSError as error:
            raise CheckError(f"cannot read the {label} name list ({type(error).__name__})") from None
        if not names or not all(names):
            raise CheckError(f"the {label} name list is empty or unreadable")
        lists.append(names)
    if len(lists[0]) != len(lists[1]):
        raise CheckError("the two name lists have different lengths")
    return lists[0] + lists[1]


class NameFinder:
    def __init__(self, names):
        self.names = [set(n) for n in names]
        self.parts = set().union(*self.names)
        self.joined = {a + b for n in names for a, b in zip(n, n[1:])}

    def find(self, text):
        """Return None, "part" for one name part, or "name" for two parts of the same name."""
        found = words(text)
        hits = self.parts.intersection(found)
        if any(len(n & hits) >= 2 for n in self.names):
            return "name"
        if any(j in w for w in found for j in self.joined):
            return "name"
        return "part" if hits else None


def git(root, *args, data=None):
    done = subprocess.run(["git", *args], cwd=root, input=data, capture_output=True)
    if done.returncode:
        raise CheckError(f"git {args[0]} failed")
    return done.stdout


def index_entries(root):
    """Yield (mode, path, content) for every file in the index, which is what a commit records."""
    entries = []
    for record in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            mode, sha, _ = meta.split()
            entries.append((mode.decode(), sha, path.decode("utf-8", "replace")))
    for mode, sha, path in entries:
        yield mode, path, b"" if mode == "160000" else git(root, "cat-file", "blob", sha.decode())


def kind_of(path, content):
    for suffix in PurePosixPath(path.lower()).suffixes:
        if suffix in BLOCKED_BY_EXTENSION:
            return BLOCKED_BY_EXTENSION[suffix]
    for offset, magic, kind in MAGIC:
        if content[offset : offset + len(magic)] == magic and (magic != b"BM" or b"\0" in content[:64]):
            return kind
    return None


def line_hash(line):
    return hashlib.sha256(line.strip().encode("utf-8")).hexdigest()


def load_exceptions(entries):
    """Read exceptions from the index, so they are committed and reviewed like any other file."""
    allowed = set()
    for _, path, content in entries:
        if path == EXCEPTIONS:
            for line in content.decode("utf-8", "replace").splitlines():
                if line.strip() and not line.startswith("#"):
                    allowed.add(tuple(line.strip().split("\t")))
    return allowed


def check_text(shown, text, finder, allowed=frozenset(), path=None):
    problems = []
    for number, line in enumerate(text.splitlines(), 1):
        found = finder.find(line)
        if found == "name" or (found == "part" and (path, line_hash(line)) not in allowed):
            problems.append(f"{shown}:{number}: student name")
        if EMBEDDED_IMAGE.search(line):
            problems.append(f"{shown}:{number}: embedded image")
    return problems


def check_index(root, finder):
    entries = list(index_entries(root))
    allowed = load_exceptions(entries)
    problems = []
    for position, (mode, path, content) in enumerate(entries, 1):
        shown = path
        if finder.find(path):
            shown = f"<path hidden, entry {position} of git ls-files>"
            problems.append(f"{shown}: student name in the path")
        if mode == "160000":
            problems.append(f"{shown}: nested repository, which cannot be checked")
            continue
        kind = kind_of(path, content)
        if kind:
            problems.append(f"{shown}: {kind} file")
            continue
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:
            problems.append(f"{shown}: not plain UTF-8 text, so it cannot be checked")
            continue
        # The check's own pattern for embedded images is not an embedded image.
        found = check_text(shown, text, finder, allowed, path)
        if path in ("scripts/check_private.py", "tests/test_check_private.py"):
            found = [p for p in found if not p.endswith("embedded image")]
        problems += found
    return len(entries), problems


def main():
    parser = argparse.ArgumentParser(description="Block private data from git.")
    parser.add_argument("--message", type=Path, help="check this commit message file instead")
    args = parser.parse_args()
    root = Path(git(".", "rev-parse", "--show-toplevel").decode().strip())
    finder = NameFinder(load_names(root))
    if args.message:
        count, problems = 1, check_text("commit message", args.message.read_text("utf-8", "replace"), finder)
    else:
        count, problems = check_index(root, finder)
    for problem in problems:
        print(f"BLOCKED  {problem}")
    print(f"check_private: {count} file(s) checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckError as error:
        print(f"check_private: could not run: {error}", file=sys.stderr)
    except Exception as error:  # A traceback could print a folder name, so show only the type.
        print(f"check_private: could not run: {type(error).__name__}", file=sys.stderr)
    sys.exit(2)
