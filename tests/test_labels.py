"""Tests of the tracks and the labelling pages, on invented clips and drawn faces. No student data and no recognition model.

    python tests/test_labels.py
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "scripts")]
import video_tracks as vt

BROWSER = next((b for b in ("C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
                if Path(b).exists()), None)
RULES = {"min_overlap": 0.3, "max_gap_frames": 15}


def face(x, y, size=40):
    return {"box": np.array([x, y, x + size, y + size], float), "score": 0.9, "landmarks": np.zeros((5, 2))}


def ids(tracks):
    return sorted(sorted(t) for t in tracks)


class LinkTest(unittest.TestCase):
    def test_every_face_is_in_exactly_one_track(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            found = [[face(*rng.uniform(0, 200, 2), rng.uniform(20, 80)) for _ in range(rng.integers(0, 6))] for _ in range(40)]
            tracks = vt.link(found, **RULES)
            joined = [item for t in tracks for item in t]
            self.assertEqual(sorted(joined), [(i, f) for i, faces in enumerate(found) for f in range(len(faces))])
            for t in tracks:  # One face per frame, in order.
                self.assertTrue(all(a[0] < b[0] for a, b in zip(t, t[1:])))

    def test_two_people_stay_apart_whatever_their_size_or_order(self):
        found = [[face(10 + 3 * i, 10), face(200 - 3 * i, 150, 90)][:: 1 if i % 2 else -1] for i in range(20)]
        tracks = vt.link(found, **RULES)
        self.assertEqual([len(t) for t in tracks], [20, 20])
        for t in tracks:
            self.assertEqual(len({found[i][f]["box"][1] for i, f in t}), 1)

    def test_gap(self):
        for missing, count in ((15, 1), (16, 2)):
            found = [[face(10, 10)]] + [[]] * missing + [[face(12, 10)]]
            self.assertEqual(len(vt.link(found, **RULES)), count)

    def test_a_face_far_away_starts_a_new_track(self):
        self.assertEqual(ids(vt.link([[face(0, 0)], [face(100, 0)]], **RULES)), [[(0, 0)], [(1, 0)]])

    def test_overlap(self):
        self.assertEqual(vt.overlap([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(vt.overlap([0, 0, 10, 10], [10, 0, 20, 10]), 0)
        self.assertAlmostEqual(vt.overlap([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)

    def test_spread(self):
        self.assertEqual(vt.spread(list(range(100)), 3), [0, 50, 99])
        self.assertEqual(vt.spread([7], 12), [7])


def make_clip(path, count=40):
    """Two drawn heads: one crosses the picture, one appears later."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (352, 640))
    for i in range(count):
        image = np.full((640, 352, 3), 200, np.uint8)
        cv2.circle(image, (60 + 4 * i, 200), 30, (90, 120, 200), -1)
        if i >= 20:
            cv2.circle(image, (250, 480), 24, (60, 90, 160), -1)
        out.write(image)
    out.release()


def fake_find():
    """A stand-in for the detector that knows where the heads were drawn."""
    count = iter(range(10**6))

    def find(image):
        i = next(count)
        return [face(30 + 4 * i, 170, 60)] + ([face(226, 456, 48)] if i >= 20 else [])
    return find


SELF_TEST = """
<script>
const log = [], check = (name, ok) => { if (!ok) log.push(name); };
const pick = (node, value) => { const s = node.querySelector("select"); s.value = value; s.dispatchEvent(new Event("change")); };
const type = (node, value) => { const n = node.querySelector("input[type=number]"); n.value = value; n.dispatchEvent(new Event("input")); };
const press = (name, value) => { const r = [...document.getElementsByName(name)].find(x => x.value === value); r.checked = true; r.dispatchEvent(new Event("change")); };
const rows = () => csv().trim().split("\\r\\n").map(l => l.split(","));
const boxes = document.querySelectorAll("#tracks .card");
check("one box per track", boxes.length === DATA.tracks.length);
check("nothing is filled in", rows().slice(2).every(r => r[3] === "unanswered"));
check("no choice is suggested", [...document.querySelectorAll("select")].every(s => s.value === "") && !document.querySelector("input:checked"));
pick(boxes[0], "S02"); pick(boxes[1], "unknown");
check("an unknown person needs a number", rows().some(r => r[1] === "T002" && r[3] === "unanswered"));
type(boxes[1], 1);
check("numbered", answers["track,T002,who"] === "unknown_1");
$("add").click(); let extra = document.querySelector("#added .card"); pick(extra, "S03");
extra.querySelectorAll("input[type=number]")[1].value = 4; extra.querySelectorAll("input[type=number]")[1].dispatchEvent(new Event("input"));
const asked = [...document.querySelectorAll("#people h3")].map(h => h.textContent).join();
check("people: " + asked, asked === (DATA.asks_entered ? "S02,S03,Unknown person 1" : ""));
if (DATA.asks_entered) { press("person,S02,entered", "entered"); press("person,S03,entered", "only_visible"); press("person,unknown_1,entered", "only_visible"); }
press("labeller,all,role", "collector"); press("labeller,all,saw_old_results", "no");
check("not finished before the clip is watched", cards.some(c => !answered(c)));
press("clip,all,watched", "yes");
check("finished", cards.every(answered));
const saved = csv(); check("load", load(saved) && csv() === saved);
check("foreign file refused", !load(saved.replaceAll(DATA.page_id, "x")));
pick(document.querySelectorAll("#tracks .card")[0], "not_a_face");
check("a person who is no longer named is not saved", !csv().includes("person,S02"));
load(saved);
const broken = [...document.images].map(i => { i.loading = "eager"; return i.decode().catch(() => log.push("picture missing")); });
const ready = new Promise(r => { const v = $("clip"); v.onloadedmetadata = r; v.onerror = () => { log.push("clip error " + v.error.code); r(); }; if (v.readyState) r(); });
Promise.all([...broken, SKIP_CLIP ? 0 : ready]).then(() => { document.title = "RESULT " + (log.join("; ") || "ok"); document.body.append(el("pre", { id: "saved", textContent: saved })); });
</script>"""


class PageTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        clip = self.folder / "clip.mp4"
        make_clip(clip)
        self.found = vt.find_tracks(clip, fake_find(), RULES)
        self.out = self.folder / "pages"
        self.out.mkdir()
        for name in ("test2", "test"):
            vt.make_pictures(clip, self.found["tracks"], self.out / name, {"faces": 12, "box_scale": 2.0})
            shutil.copyfile(clip, self.out / f"{name}.mp4")
            vt.write_page(self.out, name, self.found, ["S01", "S02", "S03"])
        vt.write_reference(self.out, {s: {f"{s}_P1": np.zeros((20, 20, 3), np.uint8)} for s in ("S01", "S02", "S03")})

    def test_tracks_and_pictures(self):
        self.assertEqual([len(t["faces"]) for t in self.found["tracks"]], [40, 20])
        self.assertEqual(self.found["frames"], 40)
        sheet = cv2.imread(str(self.out / "test2/T001.jpg"))
        self.assertEqual(sheet.shape, (300, 900, 3))  # 12 faces in two rows of six
        for tile in (sheet[y : y + 150, x : x + 150] for y in (0, 150) for x in range(0, 900, 150)):
            self.assertLess(abs(tile[75, 75].astype(int) - [90, 120, 200]).max(), 25)  # The drawn head is in the middle.

    def test_no_prediction_score_or_path_on_the_pages(self):
        for name in ("label_test2.html", "label_test.html", "reference.html"):
            text = (self.out / name).read_text("utf-8")
            self.assertNotRegex(text, r"https?://|score|similar|predicted_as|suggest")
            self.assertNotIn(str(self.folder), text)
            self.assertNotIn(self.folder.as_uri(), text)
        data = json.loads(re.search(r"const DATA = (.*);\n", (self.out / "label_test2.html").read_text("utf-8"))[1])
        self.assertEqual(set(data), {"clip", "asks_entered", "students", "seconds", "tracks", "page_id"})
        self.assertEqual(set(data["tracks"][0]), {"id", "faces", "from", "to"})

    @unittest.skipUnless(BROWSER, "needs Chrome or Edge")
    def test_labelling_in_a_browser(self):
        for name in ("test2", "test"):
            page = self.out / f"self_{name}.html"  # mp4v clips do not play in browsers, so the real clip is checked separately.
            page.write_text((self.out / f"label_{name}.html").read_text("utf-8").replace("</body>", SELF_TEST.replace("SKIP_CLIP", "true") + "</body>"), "utf-8")
            done = subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-first-run", "--allow-file-access-from-files", f"--user-data-dir={self.folder / 'profile'}", "--virtual-time-budget=8000",
                                   "--dump-dom", page.as_uri()], capture_output=True, timeout=60)
            text = done.stdout.decode("utf-8", "replace")
            self.assertIn("<title>RESULT ok</title>", text, re.findall("<title>.*?</title>", text))
            self.assertIn("track,T002,who,unknown_1", text)
            self.assertIn("added,P1,second,4", text)
            self.assertEqual("person,S02,entered,entered" in text, name == "test2")


if __name__ == "__main__":
    unittest.main()
