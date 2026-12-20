"""CPU checks for the shipped Colab's Python imports and setup guards."""
import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class ProductionNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(__file__).resolve().parents[2]
        notebook = json.loads((repo / "AI_Voice_Editor_Production_Colab.ipynb").read_text())
        cls.cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]

    def test_all_cells_compile_and_backend_imports_resolve(self):
        for i, cell in enumerate(self.cells):
            with self.subTest(cell=i):
                tree = ast.parse(cell)
                compile(tree, f"cell {i}", "exec")
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module and (
                        node.module == "auk_reliability" or node.module.startswith("auk_reliability.")
                    ):
                        exec(compile(ast.Module(body=[node], type_ignores=[]), f"cell {i} import", "exec"), {})

    def test_step1_completes_without_downloads_with_installed_backend(self):
        # A new process isolates the notebook's actual module-reload and umask
        # logic. Stub apt/git/pip actions, not the Python import, assertion or code.
        runner = r'''
import contextlib, io, json, subprocess, sys
from pathlib import Path
from unittest.mock import patch

cell, root = json.load(sys.stdin)
cell = cell.replace('WORK_DIR = "/content/auk-production"', f'WORK_DIR = {root!r}')
ns = {}

def no_download(args, **kwargs):
    if args[:2] in (["apt-get", "-qq"], [sys.executable, "-m"]):
        return subprocess.CompletedProcess(args, 0)
    if args[0] == "git" and args[3:5] == ["rev-parse", "HEAD"]:
        return subprocess.CompletedProcess(args, 0, stdout=ns["BACKEND_COMMIT"]+"\n")
    if args[0] == "git":
        return subprocess.CompletedProcess(args, 0, stdout="")
    raise AssertionError(args)

with patch.object(subprocess, "run", side_effect=no_download):
    exec(compile(cell, "Colab Step 1", "exec"), ns)
assert ns["RUNS_DIR"] and callable(ns["_installed_remix"])
'''
        with tempfile.TemporaryDirectory() as folder:
            run = subprocess.run([sys.executable, "-c", runner],
                                 input=json.dumps([self.cells[0], str(Path(folder) / "work")]),
                                 text=True, capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Installed 0.6.6 from GitHub", run.stdout)

    def test_step4c_default_does_not_generate(self):
        cell = next(c for c in self.cells if c.startswith("# @title Step 4c."))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            exec(compile(cell, "Colab Step 4c", "exec"), {})
        self.assertIn("Nothing runs on Run all", output.getvalue())


if __name__ == "__main__":
    unittest.main()
