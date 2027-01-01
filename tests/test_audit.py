"""python3 -m unittest discover tests    (needs git; never touches the network)"""
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import audit

CLEAN = {
    "README.md": "[spec](owl/product.md) ![pic](a%20b.png) [docs](docs/) [ci](../../actions)\n"
                 "[site](https://example.com/x) [here](#top) <a href=\"LICENSE\">MIT</a>\n",
    "owl/product.md": "# p\n\n- [api](components/api.md#state)\n- [rules][r]\n\n[r]: constraints.md\n",
    "owl/components/api.md": "[home](/README.md)\n",
    "owl/constraints.md": "",
    "docs/README.md": "[guide](guide.md)\n",
    "docs/guide.md": "",
    "a b.png": "",
    "LICENSE": "",
}


def check(**changes):
    files = {**CLEAN, **{k: v for k, v in changes.pop("files", {}).items()}}
    files = {k: v for k, v in files.items() if v is not None}
    return audit.check_docs(files, files.__getitem__)


class Docs(unittest.TestCase):
    def test_a_clean_tree_reports_nothing(self):
        self.assertEqual([], [x for found in check().values() for x in found])

    def test_missing_spec(self):
        found = check(files={"owl/product.md": None})
        self.assertEqual(["owl/product.md"], found["missing spec"])

    def test_broken_links_of_each_form(self):
        found = check(files={"docs/guide.md": "[a](no.md) ![b](no.png) <img src='no.svg'>\n\n[c]: no.txt\n"})
        self.assertEqual({"no.md", "no.png", "no.svg", "no.txt"},
                         {b.split(" -> ")[1] for b in found["broken link"]})

    def test_broken_links_in_html(self):
        text = ("<a href=no1.md>x</a> <video src='no2.mp4' poster=\"no3.png\"></video>\n"
                "<source srcset=\"no4.png 1x, no5.png 2x\"> <img alt='src=ok' src=no6.png>\n")
        self.assertEqual(["no1.md", "no2.mp4", "no3.png", "no4.png", "no5.png", "no6.png"],
                         [b.split(" -> ")[1] for b in
                          check(files={"docs/guide.md": text})["broken link"]])

    def test_wrong_letter_case_is_broken(self):
        self.assertEqual(["docs/guide.md -> readme.md"],
                         check(files={"docs/guide.md": "[a](readme.md)"})["broken link"])

    def test_code_comments_and_math_hold_no_links(self):
        text = "`[a](b)` ``x ` [a](b)`` <!-- [a](b) --> $[f](B) = 1$\n\n```md\n[a](b)\n```\n\n$$\n[f](B)\n$$\n"
        self.assertEqual([], check(files={"docs/guide.md": text})["broken link"])

    def test_a_wrapped_interval_is_not_a_link(self):
        text = "defaults to\n  [-1, 1]: a policy\n"
        self.assertEqual([], check(files={"docs/guide.md": text})["broken link"])

    def test_a_link_after_code_or_a_price_still_counts(self):
        text = "```\nx\n```\n[a](no1.md) costs $5, [b](no2.md) costs $6\n"
        self.assertEqual(2, len(check(files={"docs/guide.md": text})["broken link"]))

    def test_orphan(self):
        self.assertEqual(["docs/lost.md"], check(files={"docs/lost.md": ""})["orphan"])

    def test_only_root_agent_files_need_no_link(self):
        found = check(files={"AGENTS.md": "", "CLAUDE.md": "", "docs/AGENTS.md": "",
                             "docs/CLAUDE.md": "", "NOTES.md": ""})
        self.assertEqual(["NOTES.md", "docs/AGENTS.md", "docs/CLAUDE.md"], found["orphan"])

    def test_orphans_that_link_to_each_other_are_still_orphans(self):
        found = check(files={"x.md": "[y](y.md)", "y.md": "[x](x.md)"})
        self.assertEqual(["x.md", "y.md"], found["orphan"])

    def test_a_spec_file_only_the_readme_links_to_is_an_orphan(self):
        found = check(files={"README.md": CLEAN["README.md"] + "[z](owl/z.md)", "owl/z.md": ""})
        self.assertEqual(["owl/z.md"], found["orphan"])

    def test_gap_tags(self):
        text = ("- done\n- a [partial: needs `[x]` and [y](constraints.md)]\n"
                "- b [not-implemented: two\n  lines]\n- c [unclear: who?]\n- say `[partial: ...]`\n")
        self.assertEqual(
            ["owl/components/api.md:2 [partial: needs `[x]` and [y](constraints.md)]",
             "owl/components/api.md:3 [not-implemented: two lines]"],
            check(files={"owl/components/api.md": text})["gap"])


def run(**changes):
    return {"head_sha": "h", "head_branch": "main", "workflow_id": 1, "event": "push", "name": "CI",
            "created_at": "2026-01-01", "conclusion": "failure", "html_url": "u", **changes}


class CI(unittest.TestCase):
    def ci(self, *runs, by_sha=None):
        """by_sha: what GitHub answers when asked for one commit's runs."""
        def get(path):
            if "/pulls" in path:
                return [{"number": 7, "head": {"sha": "p"}}]
            if "head_sha=" in path:
                answer = by_sha[path.split("head_sha=")[1].split("&")[0]]
                if isinstance(answer, Exception):
                    raise answer
                return {"workflow_runs": answer}
            return {"workflow_runs": list(runs)}
        with mock.patch.object(audit, "get", side_effect=get):
            return audit.ci("sel", "main", "h")

    def test_main_and_open_pull_requests(self):
        self.assertEqual((["main: CI failure u", "#7: CI timed_out u"], []), self.ci(
            run(), run(head_sha="p", head_branch="fix", conclusion="timed_out")))

    def test_old_commits_and_repaired_runs_are_left_out(self):
        self.assertEqual(([], []), self.ci(
            run(head_sha="old"), run(), run(created_at="2026-01-02", conclusion="success")))

    def test_a_run_in_progress_is_unread_and_hides_no_earlier_failure(self):
        going = run(created_at="2026-01-02", conclusion=None)
        self.assertEqual(([], ["CI: main CI still running"]), self.ci(going))
        self.assertEqual((["main: CI failure u"], ["CI: main CI still running"]), self.ci(going, run()))

    def test_a_head_missing_from_a_full_page_is_asked_for_by_commit(self):
        page = [run(head_sha="old")] * 100
        self.assertEqual((["#7: CI failure u"], ["CI: main: offline"]), self.ci(
            *page, by_sha={"h": audit.Unread("offline"), "p": [run(head_sha="p", head_branch="fix")]}))

    def test_a_full_page_that_holds_one_workflow_still_asks_for_the_commit(self):
        # The newest 100 runs include this commit's successful CI, and leave out
        # the same commit's failed Lint. Trusting the page would call CI clean.
        page = [run(conclusion="success")] + [run(head_sha="old")] * 99
        lint = run(workflow_id=2, name="Lint", conclusion="failure", html_url="lint")
        self.assertEqual((["main: Lint failure lint"], []), self.ci(
            *page, by_sha={"h": [run(conclusion="success"), lint], "p": []}))


class Reading(unittest.TestCase):
    def test_reads_a_clone_and_never_follows_a_symbolic_link(self):
        with tempfile.TemporaryDirectory() as temp:
            origin, clone = os.path.join(temp, "origin"), os.path.join(temp, "clone")
            os.mkdir(origin)
            with open(os.path.join(origin, "README.md"), "w") as f:
                f.write("[gone](gone.md)")
            os.symlink("/etc/hosts", os.path.join(origin, "evil.md"))
            for args in (["init", "-q"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
                subprocess.run(["git", "-C", origin, *args], env=audit.GIT_ENV, check=True)
            commit, files, read = audit.read_tree("file://" + origin, clone)
            self.assertEqual([".git"], os.listdir(clone))
            self.assertEqual("", read("evil.md"))
            found = audit.check_docs(files, read)
        self.assertEqual(40, len(commit))
        self.assertEqual(["README.md -> gone.md"], found["broken link"])

    def test_what_could_not_be_read_is_never_reported_clean(self):
        with mock.patch.object(audit, "read_tree", side_effect=audit.Unread("offline")):
            result = audit.audit("sel", "unused")
        text = audit.report({"sel": result}, "2026-01-01")
        self.assertIn("**unread**: files: offline", text)
        self.assertNotIn("nothing found", text)
        with mock.patch.object(audit, "audit", return_value=result), \
             mock.patch.object(sys, "argv", ["audit.py", "sel"]), mock.patch("builtins.print"):
            self.assertEqual(2, audit.main())

    def test_no_credential_reaches_git_or_github(self):
        self.assertEqual({"PATH", "HOME", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT"},
                         set(audit.GIT_ENV))
        self.assertEqual(os.devnull, audit.GIT_ENV["HOME"])
        with mock.patch.object(audit.urllib.request, "urlopen", side_effect=OSError) as sent:
            self.assertRaises(audit.Unread, audit.get, "/x")
        request = sent.call_args.args[0]
        self.assertEqual("GET", request.get_method())
        self.assertEqual({"Accept", "User-agent"}, set(request.headers))


if __name__ == "__main__":
    unittest.main()
