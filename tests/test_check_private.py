"""Tests for scripts/check_private.py, using invented names in temporary repositories.

Run: python tests/test_check_private.py
Each test makes real commits through the real hooks, so it also proves that the hooks work. Pushes go to a second
temporary repository on the same disk, never to the internet.
"""

import getpass
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
# Invented words, not real names. "Fedbac" uses only letters that also occur in hashes.
ENGLISH = ["Zorbek Quilnor Vastrim", "Pludra Fedbac Ximvel"]
ARABIC = ["زربكط قلنورض فسطرمظ", "بلدرغ خمفلث"]
HASH = "0fedbac1" * 8


class CheckPrivateTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)
        self.repo = self.temp / "repo"
        self.arabic = self.repo / "Smart_Attendence_System" / "images"
        self.english = self.temp / "Smart_Attendence_System" / "SMS_code" / "data" / "images"
        for folder, names in ((self.arabic, ARABIC), (self.english, ENGLISH)):
            for name in names:
                (folder / name).mkdir(parents=True)
        shutil.copytree(PROJECT / "scripts" / "hooks", self.repo / "scripts" / "hooks")
        shutil.copy(PROJECT / "scripts" / "check_private.py", self.repo / "scripts")
        self.git("init", "-q")
        for key, value in (("user.name", "attendance-research"), ("user.email", "authors@example.invalid"),
                           ("core.hooksPath", "scripts/hooks"), ("core.autocrlf", "false")):
            self.git("config", key, value)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True, encoding="utf-8")

    def commit(self, path, content, message="Add a file"):
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        added = self.git("add", "-f", path)
        self.assertEqual(added.returncode, 0, added.stderr)
        done = self.git("commit", "-m", message)
        return done.returncode == 0, done.stdout + done.stderr

    def assertBlocked(self, path, content, expected, message="Add a file"):
        ok, output = self.commit(path, content, message)
        self.assertFalse(ok, "the commit should have been blocked")
        self.assertIn(expected, output)
        self.assertNotEqual(self.git("rev-parse", "--verify", "HEAD").returncode, 0, "a commit was recorded")
        for word in " ".join(ENGLISH + ARABIC).split():
            self.assertNotIn(word.lower(), output.lower(), "the output shows a name")

    def test_clean_commit_is_allowed(self):
        ok, output = self.commit("docs/ok.md", "S01 has 5 photos.\nA normal line, عادي.\n")
        self.assertTrue(ok, output)
        ok, output = self.commit("scripts/check_private.py", (PROJECT / "scripts/check_private.py").read_bytes())
        self.assertTrue(ok, output)

    def test_names_are_blocked_and_line_is_reported(self):
        forms = {
            "full English name": "Zorbek Quilnor Vastrim",
            "lower case with underscores": "path/zorbek_quilnor_vastrim/x",
            "first and last only": "Vastrim, Zorbek",
            "single part": "seen: Pludra.",
            "camel case": "ZorbekQuilnor",
            "run together": "user zorbekquilnor99",
            "full Arabic name": ARABIC[0],
            "single Arabic part": ARABIC[1].split()[0],
            "Arabic with vowel marks": "بَلدرغ",
            "JSON escapes": json.dumps(ARABIC[1]),
            "URL encoding": "%D8%A8%D9%84%D8%AF%D8%B1%D8%BA",
        }
        for label, text in forms.items():
            with self.subTest(label):
                self.assertBlocked("notes.txt", f"first line\n{text}\n", "notes.txt:2: student name")

    def test_only_a_complete_hash_is_ignored(self):
        ok, output = self.commit("lock.txt", f"--hash=sha256:{HASH}\n")
        self.assertTrue(ok, output)
        for text in (f"{HASH} Fedbac", HASH[:-1], "id 0fedbac1"):
            with self.subTest(text):
                ok, output = self.commit("lock.txt", text + "\n")
                self.assertFalse(ok)
                self.assertIn("lock.txt:1: student name", output)

    def test_name_in_path_is_blocked_and_hidden(self):
        self.assertBlocked("data/Pludra Ximvel/list.txt", "x\n", "student name in the path")

    def test_name_in_commit_message_is_blocked(self):
        self.assertBlocked("ok.txt", "x\n", "commit message:1: student name", message="Fix Pludra")

    def test_private_file_types_are_blocked(self):
        for name in ("a.jpg", "a.PNG", "a.svg", "a.mp4", "a.avi", "a.zip", "a.tar.gz", "a.sqlite3", "a.db", "a.h5",
                     "a.pt", "a.pth", "a.onnx", "a.npy", "a.npz", "a.pkl", "a.safetensors"):
            with self.subTest(name):
                self.assertBlocked(name, "x\n", f"{name}: ")
                self.git("rm", "-q", "--cached", "-f", name)

    def test_disguised_and_binary_files_are_blocked(self):
        samples = {"jpeg": b"\xff\xd8\xff\xe0rest", "zip": b"PK\x03\x04rest", "sqlite": b"SQLite format 3\0",
                   "hdf5": b"\x89HDF\r\n", "numpy": b"\x93NUMPY\x01", "mp4": b"\0\0\0\x18ftypmp42",
                   "unknown binary": b"abc\0\x01\x02", "bad encoding": b"caf\xe9 \xff"}
        for label, content in samples.items():
            with self.subTest(label):
                self.assertBlocked("data.txt", content, "data.txt: ")

    def test_notebook_with_image_output_is_blocked(self):
        self.assertBlocked("a.ipynb", '{"data": {\n"image/png": "iVBORw0"}}\n', "a.ipynb:2: embedded image")

    def test_staged_content_is_checked_not_the_working_copy(self):
        (self.repo / "a.txt").write_text("Pludra\n", encoding="utf-8")
        self.git("add", "a.txt")
        (self.repo / "a.txt").write_text("clean\n", encoding="utf-8")
        self.assertNotEqual(self.git("commit", "-m", "x").returncode, 0)

    def test_exception_covers_one_reviewed_line_but_never_two_parts(self):
        single, double = "Cited author: Pludra, A.", "Pludra Ximvel"
        rows = "".join(f"refs.bib\t{hashlib.sha256(s.encode()).hexdigest()}\n" for s in (single, double))
        ok, output = self.commit("configs/name_exceptions.txt", rows)
        self.assertTrue(ok, output)
        ok, output = self.commit("refs.bib", single + "\n")
        self.assertTrue(ok, output)
        ok, output = self.commit("refs.bib", f"{single}\n{double}\n")
        self.assertFalse(ok)
        self.assertIn("refs.bib:2: student name", output)

    def test_missing_name_list_blocks_the_commit(self):
        shutil.rmtree(self.english)
        self.assertBlocked("ok.txt", "x\n", "cannot read the English name list")

    def test_personal_paths_and_account_name_are_blocked(self):
        # Joined here so that this file contains no such path itself.
        for parts, sep in ((("C:", "Users", "someone", "x"), "\\"), (("C:", "Users", "someone"), "\\\\"),
                           (("file:///C:", "Users", "someone"), "/"), (("", "mnt", "c", "Users", "someone"), "/"),
                           (("", "c", "Users", "someone"), "/"), (("", "home", "someone", ".cache"), "/"),
                           (("OneDrive", "Desktop"), "\\")):
            with self.subTest(sep.join(parts)):
                self.assertBlocked("a.md", f"open {sep.join(parts)}\n", "a.md:1: personal folder path")
        self.assertBlocked("a.md", f"on {getpass.getuser()}'s computer\n", "a.md:1: account name")
        ok, output = self.commit("a.md", "D:\\attendance_work\\tmp and https://example.org/users/x and C:\\Users\\<you>\n")
        self.assertTrue(ok, output)


class PushTest(CheckPrivateTest):
    """Pushes to a local bare repository. --no-verify is used on commits only, to get bad ones past the first hook."""

    def setUp(self):
        super().setUp()
        self.remote = self.temp / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(self.remote)], check=True)
        self.git("remote", "add", "origin", str(self.remote))
        self.git("checkout", "-q", "-b", "main")
        self.force("ok.txt", "clean\n")

    def force(self, path, content, message="Add a file", **identity):
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        self.git("add", "-f", path)
        done = subprocess.run(["git", "commit", "-q", "--no-verify", "-m", message], cwd=self.repo, capture_output=True,
                              env=os.environ | identity)
        self.assertEqual(done.returncode, 0)

    def push(self, *args):
        done = self.git("push", "origin", *(args or ["main"]))
        return done.returncode == 0, done.stdout + done.stderr

    def refs(self):
        done = subprocess.run(["git", "for-each-ref"], cwd=self.remote, capture_output=True, text=True, check=True)
        return done.stdout

    def assertPushBlocked(self, expected, *args):
        before = self.refs()
        ok, output = self.push(*args)
        self.assertFalse(ok, "the push should have been blocked")
        self.assertIn(expected, output)
        self.assertEqual(self.refs(), before, "the remote changed")
        for word in " ".join(ENGLISH + ARABIC).split():
            self.assertNotIn(word.lower(), output.lower(), "the output shows a name")

    def test_clean_push_is_allowed_and_only_new_commits_are_checked_next(self):
        ok, output = self.push()
        self.assertTrue(ok, output)
        self.assertIn("1 commit(s) checked, 0 problem(s)", output)
        self.force("b.txt", "clean\n")
        self.force("c.txt", "clean\n")
        ok, output = self.push()
        self.assertTrue(ok, output)
        self.assertIn("2 commit(s) checked, 0 problem(s)", output)

    def test_file_removed_in_a_later_commit_is_still_blocked(self):
        self.force("notes.txt", "Pludra\n")
        self.force("notes.txt", "clean\n")
        self.assertPushBlocked("notes.txt:1: student name")

    def test_other_private_content_is_blocked(self):
        samples = {"image file": ("a.jpg", b"\xff\xd8\xff", "a.jpg: image file"),
                   "path": ("Pludra/a.txt", "x\n", "student name in the path"),
                   "personal path": ("a.txt", "/home" + "/someone/x\n", "a.txt:1: personal folder path")}
        for label, (path, content, expected) in samples.items():
            with self.subTest(label):
                start = self.git("rev-parse", "HEAD").stdout.strip()
                self.force(path, content)
                self.assertPushBlocked(expected)
                self.git("reset", "-q", "--hard", start)

    def test_message_and_people_are_checked(self):
        samples = {"name in message": ({"message": "Fix Pludra"}, "commit message:1: student name"),
                   "email in message": ({"message": "Thanks to a.person@example.org"}, "commit message: email address"),
                   "author": ({"GIT_AUTHOR_NAME": "A Person"}, "author is not the anonymous project identity"),
                   "committer email": ({"GIT_COMMITTER_EMAIL": "a@example.org"}, "committer is not the anonymous"),
                   "student as author": ({"GIT_AUTHOR_NAME": "Pludra"}, "commit header:")}
        for label, (change, expected) in samples.items():
            with self.subTest(label):
                start = self.git("rev-parse", "HEAD").stdout.strip()
                self.force("d.txt", label + "\n", **change)
                self.assertPushBlocked(expected)
                self.git("reset", "-q", "--hard", start)

    def test_branch_name_annotated_tag_and_deletion_are_blocked(self):
        self.assertPushBlocked("student name (branch or tag name)", "main:pludra")
        self.git("tag", "-a", "v1", "-m", "x")
        self.assertPushBlocked("annotated tags are not allowed", "v1")
        self.assertTrue(self.push()[0])
        self.assertPushBlocked("deleting a remote branch", ":main")

    def test_force_push_is_blocked(self):
        self.assertTrue(self.push()[0])
        self.git("commit", "-q", "--amend", "--no-verify", "-m", "Rewritten")
        self.assertPushBlocked("the remote has commits that this push would drop", "--force", "main")

    def test_push_is_blocked_when_the_check_cannot_run(self):
        shutil.rmtree(self.english)
        self.assertPushBlocked("cannot read the English name list")
        (self.repo / "scripts/check_private.py").unlink()
        self.assertPushBlocked("")


# PushTest reuses the helpers above, not the commit tests.
for name in [n for n in vars(CheckPrivateTest) if n.startswith("test_")]:
    setattr(PushTest, name, None)


if __name__ == "__main__":
    unittest.main()
