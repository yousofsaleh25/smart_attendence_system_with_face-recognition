"""Tests for scripts/check_private.py, using invented names in temporary repositories.

Run: python tests/test_check_private.py
Each test makes real commits through the real hooks, so it also proves that the hooks work.
"""

import hashlib
import json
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
        for key, value in (("user.name", "test"), ("user.email", "test@example.invalid"),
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


if __name__ == "__main__":
    unittest.main()
