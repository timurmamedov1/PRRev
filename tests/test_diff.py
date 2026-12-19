# tests for diff line indexing and hidden unicode detection

from prrev.diff import escape_hidden_chars, find_hidden_chars, in_diff, line_index
from prrev.llm.base import ReviewItem


def _item(file="a.py", line=1, side="RIGHT"):
    return ReviewItem("warning", file, line, "s", "e", side=side)


DIFF = (
    "diff --git a/a.py b/a.py\n"
    "index 111..222 100644\n"
    "--- a/a.py\n"
    "+++ b/a.py\n"
    "@@ -10,4 +10,4 @@ def f():\n"
    " keep\n"
    "-old\n"
    "--- removed sql comment\n"
    "+new\n"
    "+++ added line\n"
    " tail\n"
    "diff --git a/b.py b/b.py\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/b.py\n"
    "@@ -0,0 +1,2 @@\n"
    "+one\n"
    "+two\n"
    "\\ No newline at end of file\n"
)


class TestLineIndex:
    def test_right_and_left_lines(self):
        index = line_index(DIFF)
        assert index["a.py"]["RIGHT"] == {10, 11, 12, 13}
        assert index["a.py"]["LEFT"] == {11, 12}
        assert index["b.py"]["RIGHT"] == {1, 2}

    def test_hunk_lines_that_look_like_headers(self):
        # "--- removed" and "+++ added" inside a hunk are content, not a new file
        index = line_index(DIFF)
        assert set(index) == {"a.py", "b.py"}

    def test_deleted_file_uses_old_path(self):
        diff = "--- a/gone.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-x\n-y\n"
        assert line_index(diff) == {"gone.py": {"RIGHT": set(), "LEFT": {1, 2}}}

    def test_quoted_path_unescaped(self):
        diff = '--- "a/caf\\303\\251.py"\n+++ "b/caf\\303\\251.py"\n@@ -1 +1 @@\n-a\n+b\n'
        assert "caf\u00e9.py" in line_index(diff)

    def test_in_diff(self):
        index = line_index(DIFF)
        assert in_diff(index, _item(line=12))
        assert in_diff(index, _item(line=11, side="LEFT"))
        # context line only on the right side
        assert not in_diff(index, _item(line=10, side="LEFT"))
        assert not in_diff(index, _item(line=99))
        assert not in_diff(index, _item(line=None))
        assert not in_diff(index, _item(file="../etc/passwd", line=10))


def _added(text, start=1):
    return f"--- a/x.py\n+++ b/x.py\n@@ -0,0 +{start},1 @@\n+{text}\n"


class TestHiddenChars:
    def test_each_class_detected(self):
        for ch in ("\u202a", "\u202e", "\u2066", "\u2069", "\u200b", "\u200d", "\u2060"):
            assert find_hidden_chars(_added(f"a{ch}b", start=5)), repr(ch)
        assert find_hidden_chars(_added("a\ufeffb"))
        assert find_hidden_chars(_added("a\U000e0041\U000e007fb"))

    def test_finding_has_file_line_and_codepoints(self):
        [item] = find_hidden_chars(_added("x\u202ey\u202e", start=7))
        assert (item.file, item.line, item.side) == ("x.py", 7, "RIGHT")
        assert item.severity == "critical"
        assert not item.notice
        assert "<U+202E>" in item.summary

    def test_leading_bom_on_first_line_exempt(self):
        assert find_hidden_chars(_added("\ufeffimport os")) == []
        # anywhere else a bom still counts
        assert find_hidden_chars(_added("\ufeffimport os", start=2))
        assert find_hidden_chars(_added("import\ufeff os"))

    def test_only_added_lines_count(self):
        diff = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,1 @@\n \u200bctx\n-\u202eold\n"
        assert find_hidden_chars(diff) == []

    def test_clean_diff(self):
        assert find_hidden_chars(DIFF) == []

    def test_escape_replaces_every_occurrence(self):
        text = "\ufeffa\u202eb\U000e0041"
        assert escape_hidden_chars(text) == "<U+FEFF>a<U+202E>b<U+E0041>"
        assert escape_hidden_chars("plain\nlines") == "plain\nlines"
