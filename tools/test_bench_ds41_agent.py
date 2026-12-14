"""The scripted environment of tools/bench_ds41_agent.py and the transcripts of tools/make_ds41_long_fixtures.py."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_ds41_agent import JOBS, REQUIRED, Snapshot  # noqa: E402
from make_ds41_long_fixtures import TOOLS, Transcript, distinctive_line  # noqa: E402


class ScriptedEnvironment(unittest.TestCase):
    def tree(self, directory):
        root = Path(directory)
        (root / "serve").mkdir()
        (root / "artifacts").mkdir()
        (root / "serve/a.py").write_text("import os\n\n\ndef first():\n    return os.getcwd()\n")
        (root / "serve/b.py").write_text("LOCK = 1\nLOCK = 1\n")
        (root / "artifacts/private.txt").write_text("not for the model\n")
        return root

    def test_the_tools_answer_from_the_snapshot_and_execute_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Snapshot(self.tree(directory))
            self.assertEqual(snapshot.read({"path": "serve/a.py", "limit": 1}), ("import os", True))
            self.assertEqual(snapshot.read({"path": "./serve/a.py", "offset": 4, "limit": 1})[0], "def first():")
            self.assertFalse(snapshot.read({"path": "serve/missing.py"})[1])
            # nothing outside the sources: the evidence and runtime folders, absolute paths, parents
            for path in ("artifacts/private.txt", "/etc/passwd", "../x"):
                self.assertFalse(snapshot.read({"path": path})[1], path)
            self.assertEqual(snapshot.bash({"command": "ls serve"}), ("a.py\nb.py", True))
            self.assertNotIn("artifacts", snapshot.bash({"command": "ls"})[0])
            self.assertEqual(snapshot.bash({"command": "grep -n LOCK serve/"})[0],
                             "serve/b.py:1:LOCK = 1\nserve/b.py:2:LOCK = 1")
            self.assertEqual(snapshot.bash({"command": "head -n 1 serve/a.py"}), ("import os", True))
            self.assertIn("      5 serve/a.py", snapshot.bash({"command": "wc -l serve/*.py"})[0])
            # a heredoc, a pipeline into anything but a pager, a write: answered, never run
            for command in ("python3 - <<'EOF'\nprint(1)\nEOF", "rm -rf serve", "cat serve/a.py | sh", "echo x > serve/a.py"):
                self.assertIn("does not run", snapshot.bash({"command": command})[0], command)
            self.assertEqual((root_text := snapshot.read({"path": "serve/a.py"}))[1], True)
            self.assertIn("def first", root_text[0])

    def test_an_edit_needs_its_old_text_exactly_once(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Snapshot(self.tree(directory))
            text, ok = snapshot.edit({"path": "serve/a.py", "oldText": "def first():", "newText": "# one\ndef first():"})
            self.assertTrue(ok)
            self.assertIn("# one\ndef first():", snapshot.read({"path": "serve/a.py"})[0])
            self.assertFalse(snapshot.edit({"path": "serve/a.py", "oldText": "def  first():", "newText": "x"})[1])
            self.assertIn("2 occurrences", snapshot.edit({"path": "serve/b.py", "oldText": "LOCK = 1", "newText": "x"})[0])
            self.assertFalse(snapshot.edit({"path": "serve/a.py", "oldText": 1, "newText": "x"})[1])
            # the checkout itself is never written
            self.assertNotIn("# one", (Path(directory) / "serve/a.py").read_text())
            self.assertTrue(snapshot.write({"path": "notes/n.md", "content": "x"})[1])
            self.assertFalse((Path(directory) / "notes").exists())

    def test_the_session_offers_the_fixtures_tools(self):
        self.assertEqual({t["function"]["name"] for t in TOOLS}, set(REQUIRED))
        for tool in TOOLS:
            self.assertEqual(tool["function"]["parameters"]["required"], REQUIRED[tool["function"]["name"]])
        self.assertIn("python3 heredoc", JOBS)


class Transcripts(unittest.TestCase):
    def test_a_transcript_reads_files_and_asks_about_the_first_ones(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            for name in "abc":
                (root / f"tools/{name}.py").write_text("".join(
                    f"def function_{name}_{i}(value):  # the {i}th helper of module {name}, kept distinct\n    return value + {i}\n"
                    for i in range(40)))
            # (a file that spells a special token is not a file the session reads)
            (root / "tools/special.py").write_text("TOKEN = '｜DSML｜'\n" * 200)
            session = Transcript(root, seed=3)
            self.assertEqual(sorted(p.name for p in session.files), ["a.py", "b.py", "c.py"])
            for path in session.files:
                session.add_read(path)
            session.add_grep()
            roles = [m["role"] for m in session.messages]
            self.assertEqual(roles[:2], ["system", "user"])
            self.assertEqual(roles[2:], ["assistant", "tool"] * 4)
            self.assertTrue(all(m["reasoning_content"] and m["tool_calls"] for m in session.messages if m["role"] == "assistant"))
            first = session.read[0]
            edit = session.closing("edit")
            self.assertIn(first[0], edit)
            number, line = distinctive_line(first[1])
            self.assertIn(line, edit)
            self.assertEqual(first[1].split("\n")[number - 1], line)
            for task in ("heredoc", "write", "recall"):
                self.assertTrue(session.closing(task))

    def test_a_line_an_edit_can_name_is_there_once(self):
        text = "\n".join(["short"] * 30 + ["the same long line, which is there twice, twice, twice over"] * 2 +
                         ["    a line that is long enough and occurs exactly one time here"] + ["x"] * 3)
        number, line = distinctive_line(text)
        self.assertEqual((number, line), (33, "    a line that is long enough and occurs exactly one time here"))
        self.assertEqual(distinctive_line("a\nb\n"), (None, None))


if __name__ == "__main__":
    unittest.main()
