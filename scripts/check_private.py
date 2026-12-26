"""Fail if any file staged or tracked by git could expose a student.

Usage (from anywhere inside the repository):
    python scripts/check_private.py                  check every file in the git index
    python scripts/check_private.py --message FILE   check a commit message
    python scripts/check_private.py --push           check every commit to be pushed (used by the pre-push hook)
    python scripts/check_private.py --history        check every commit of the current branch

What is blocked:
  * any part of a student's name, as a whole word, in a file or in its path;
  * two neighbouring parts of one student's name run together, as in a username;
  * image, video, archive, database, model and embedding files, by extension or by content;
  * any other file that is not plain text, because it cannot be checked for names;
  * text files that embed an image, such as notebooks with output;
  * folders of a user account on any computer, OneDrive paths, and the name of the account running the check.

For a push, every commit is checked, not only the last one, because all of them become public: files, paths,
messages, and author and committer, who must be the anonymous identity below. Force-pushes, deletions of remote
branches and annotated tags are blocked too.

Names are read at run time from the two photo folders, so none is stored here, and a match is
reported by file and line only. If the names cannot be read, the check fails instead of passing.

One name part alone can also be an ordinary word or a cited author. After a person has looked at
such a line, add "<path><TAB><SHA-256 of the line>" to configs/name_exceptions.txt. An exception
never excuses two parts of the same student's name on one line.

Limits: spellings that differ from the folder names are not recognised, faces cannot be
recognised inside other content, and `--no-verify` skips the hooks.

Exit codes: 0 clean, 1 private data found, 2 the check itself could not run.
"""

import argparse
import getpass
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
IDENTITY = "attendance-research <authors@example.invalid>"
ALLOWED_EMAILS = {"authors@example.invalid", "noreply@anthropic.com"}  # In commit messages.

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
# A home folder such as <drive>:/Users/<account>, in Windows, WSL, macOS or Linux form. Placeholders in <> do not match.
PERSONAL_PATH = re.compile(
    r"(?<![\w.])(?:[a-z]:|/mnt/[a-z]|/[a-z])?[\\/]+(?:users|home)[\\/]+[^\\/\s\"'`<>${}|)\]]+|\bonedrive[\\/]+\w", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w")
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
        self.account = account_pattern()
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


def account_pattern():
    """Match the name of the account running the check, as a whole word."""
    name = getpass.getuser()
    if not name:
        raise CheckError("cannot read the account name")
    return re.compile(rf"(?<![^\W_]){re.escape(name)}(?![^\W_])", re.IGNORECASE)


def git(root, *args, data=None):
    done = subprocess.run(["git", *args], cwd=root, input=data, capture_output=True)
    if done.returncode:
        raise CheckError(f"git {args[0]} failed")
    return done.stdout


def list_files(root, commit=None):
    """Return (mode, blob, path) for every file in a commit, or in the index, which is what a commit records."""
    command = ["ls-tree", "-r", "-z", "--full-tree", commit] if commit else ["ls-files", "--stage", "-z"]
    entries = []
    for record in git(root, *command).split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            fields = meta.decode().split()
            entries.append((fields[0], fields[2] if commit else fields[1], path.decode("utf-8", "replace")))
    return entries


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


def load_exceptions(root, entries):
    """Read exceptions from the same index or commit, so they are committed and reviewed like any other file."""
    allowed = set()
    for _, blob, path in entries:
        if path == EXCEPTIONS:
            for line in git(root, "cat-file", "blob", blob).decode("utf-8", "replace").splitlines():
                if line.strip() and not line.startswith("#"):
                    allowed.add(tuple(line.strip().split("\t")))
    return frozenset(allowed)


def check_text(shown, text, finder, allowed=frozenset(), path=None):
    problems = []
    for number, line in enumerate(text.splitlines(), 1):
        found = finder.find(line)
        if found == "name" or (found == "part" and (path, line_hash(line)) not in allowed):
            problems.append(f"{shown}:{number}: student name")
        if PERSONAL_PATH.search(line):
            problems.append(f"{shown}:{number}: personal folder path")
        if finder.account.search(line) and (path, line_hash(line)) not in allowed:
            problems.append(f"{shown}:{number}: account name")
        if EMBEDDED_IMAGE.search(line):
            problems.append(f"{shown}:{number}: embedded image")
    return problems


def check_file(root, finder, mode, blob, path, position, allowed):
    shown, problems = path, []
    if finder.find(path) or finder.account.search(path) or PERSONAL_PATH.search(path):
        shown = f"<path hidden, entry {position} of the file list>"
        problems.append(f"{shown}: {'student name' if finder.find(path) else 'account name'} in the path")
    if mode == "160000":
        return problems + [f"{shown}: nested repository, which cannot be checked"]
    content = git(root, "cat-file", "blob", blob)
    kind = kind_of(path, content)
    if kind:
        return problems + [f"{shown}: {kind} file"]
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        return problems + [f"{shown}: not plain UTF-8 text, so it cannot be checked"]
    found = check_text(shown, text, finder, allowed, path)
    # The check's own pattern for embedded images is not an embedded image.
    if path in ("scripts/check_private.py", "tests/test_check_private.py"):
        found = [p for p in found if not p.endswith("embedded image")]
    return problems + found


def check_files(root, finder, commit=None, seen=None):
    """Check every file in the index or in one commit. `seen` avoids reading unchanged files again."""
    entries, seen = list_files(root, commit), {} if seen is None else seen
    allowed = load_exceptions(root, entries)
    problems = []
    for position, (mode, blob, path) in enumerate(entries, 1):
        key = (mode, blob, path, allowed)
        if key not in seen:
            seen[key] = check_file(root, finder, mode, blob, path, position, allowed)
        problems += seen[key]
    return len(entries), problems


def check_message(text, finder):
    problems = check_text("commit message", text, finder)
    others = set(EMAIL.findall(text)) - ALLOWED_EMAILS
    return problems + ["commit message: email address"] * bool(others)


def check_commit(root, finder, commit, seen):
    """Check everything that one commit publishes: files, paths, message, author and committer."""
    try:
        header, _, message = git(root, "cat-file", "commit", commit).decode("utf-8").partition("\n\n")
    except UnicodeDecodeError:
        return ["commit details are not UTF-8, so they cannot be checked"]
    problems = []
    for role in ("author", "committer"):
        people = re.findall(rf"^{role} (.*) \d+ [+-]\d{{4}}$", header, re.MULTILINE)
        if people != [IDENTITY]:
            problems.append(f"{role} is not the anonymous project identity")
    problems += check_text("commit header", header, finder)
    return problems + check_message(message, finder) + check_files(root, finder, commit, seen)[1]


def commits_to_push(root, lines, finder):
    """Read git's pre-push input. Return (commits, problems)."""
    commits, problems, zero = {}, [], re.compile("0+")
    for line in lines:
        local_ref, local, remote_ref, remote = line.split()
        if zero.fullmatch(local):
            problems.append("deleting a remote branch is not allowed")
            continue
        if git(root, "cat-file", "-t", local).strip() != b"commit":
            problems.append("annotated tags are not allowed, because they carry their own author and message")
            continue
        new = [local]
        if not zero.fullmatch(remote):
            known = subprocess.run(["git", "merge-base", "--is-ancestor", remote, local], cwd=root, capture_output=True)
            if known.returncode:
                problems.append("the remote has commits that this push would drop, or that are not fetched yet")
                continue
            new.append(f"^{remote}")
        commits.update(dict.fromkeys(git(root, "rev-list", "--reverse", *new).decode().split()))
        problems += [f"{p} (branch or tag name)" for p in check_text("ref", f"{local_ref}\n{remote_ref}", finder)]
    return list(commits), problems


def check_commits(root, finder, commits):
    seen, problems = {}, []
    for commit in commits:
        problems += [f"commit {commit[:8]}: {p}" for p in check_commit(root, finder, commit, seen)]
    return problems


def main():
    parser = argparse.ArgumentParser(description="Block private data from git.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--message", type=Path, help="check this commit message file instead")
    mode.add_argument("--push", action="store_true", help="check the commits listed on standard input by git")
    mode.add_argument("--history", action="store_true", help="check every commit of the current branch")
    args = parser.parse_args()
    root = Path(git(".", "rev-parse", "--show-toplevel").decode().strip())
    finder = NameFinder(load_names(root))
    unit = "file(s)"
    if args.message:
        count, problems = 1, check_message(args.message.read_text("utf-8", "replace"), finder)
    elif args.push or args.history:
        unit, problems = "commit(s)", []
        if args.push:
            commits, problems = commits_to_push(root, sys.stdin.read().splitlines(), finder)
        else:
            commits = git(root, "rev-list", "--reverse", "HEAD").decode().split()
        count, problems = len(commits), problems + check_commits(root, finder, commits)
    else:
        count, problems = check_files(root, finder)
    for problem in problems:
        print(f"BLOCKED  {problem}")
    print(f"check_private: {count} {unit} checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckError as error:
        print(f"check_private: could not run: {error}", file=sys.stderr)
    except Exception as error:  # A traceback could print a folder name, so show only the type.
        print(f"check_private: could not run: {type(error).__name__}", file=sys.stderr)
    sys.exit(2)
