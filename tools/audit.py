#!/usr/bin/env python3
"""Report what the covered repositories still owe, without changing any of them.

    python3 tools/audit.py                 # every covered repository
    python3 tools/audit.py sel sel2rtl     # only these

Prints a dated Markdown report: per repository, a missing owl/product.md, broken
relative links, orphan .md files, failing CI on the default branch and on open
pull requests, and the [partial] and [not-implemented] tags in owl/.

It reads public data anonymously: it takes no token, uses no git credential, and
only ever sends GET requests and `git clone`. It does not check #anchors or
external URLs. Anything it could not read is listed as unread, never as clean.

Exit status: 0 nothing found, 1 something found, 2 something could not be read.
"""
import argparse
import datetime
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

OWNER = "tjamescouch"
# owl/constraints.md: public repositories created from `sel` onward, plus exactus.
SINCE = "2026-12-14"
ALSO = {"exactus"}

# Agent tools open these by name, so nothing needs to link to them.
OPENED_BY_NAME = {"AGENTS.md", "CLAUDE.md"}

FAILED = {"failure", "timed_out", "startup_failure"}
# A link such as ../../issues in a root file leaves the tree but works on github.com.
GITHUB_PAGES = {"actions", "commits", "discussions", "issues", "pulls", "releases", "wiki"}

GIT_ENV = {
    "PATH": os.environ.get("PATH", ""),
    "HOME": os.devnull,  # so that no ~/.netrc is found
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_TERMINAL_PROMPT": "0",
}


# --- Markdown ---------------------------------------------------------------

def blank(match):
    return re.sub(r"[^\n]", " ", match.group())


def prose(text):
    """Blank out what GitHub does not read as prose, keeping every offset:
    fenced blocks, code spans, comments and $math$."""
    text = re.sub(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)", blank, text,
                  flags=re.S | re.M)
    text = re.sub(r"(?<!`)(`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)\1(?!`)", blank, text, flags=re.S)
    text = re.sub(r"<!--.*?-->", blank, text, flags=re.S)
    text = re.sub(r"\$\$.+?\$\$", blank, text, flags=re.S)
    return re.sub(r"(?<![\w$\\])\$(?=[^\s$])[^$\n]*?(?<=[^\s\\])\$(?![\w$])", blank, text)


LINKS = [
    re.compile(r"\]\(\s*(?:<([^>\n]*)>|((?:[^\s()\\]|\\.|\([^\s()]*\))+))"),  # [a](b), ![a](b)
    # [a]: b "title", alone on its line; prose may wrap onto "[-1, 1]: a policy"
    re.compile(r"^ {0,3}\[[^\]\n]+\]:[ \t]*<?([^\s>]+)>?[ \t]*(?:[\"'(].*)?$", re.M),
]
HTML_TAG = re.compile(r"<[a-zA-Z](?:[^>\"']|\"[^\"]*\"|'[^']*')*>")
HTML_LINK = re.compile(r"\s(href|src|srcset|poster)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'>]+))", re.I)


def links(text):
    text = prose(text)
    found = [next(g for g in m.groups() if g is not None)
             for pattern in LINKS for m in pattern.finditer(text)]
    for tag in HTML_TAG.finditer(text):
        for m in HTML_LINK.finditer(tag.group()):
            value = next(g for g in m.groups()[1:] if g is not None)
            if m.group(1).lower() == "srcset":  # "a.png 1x, b.png 2x"
                found += [part.split()[0] for part in re.split(r",\s+", value) if part.strip()]
            else:
                found.append(value)
    return found


def resolve(source, link):
    """The repository path a relative link names, or None if it is not one to check."""
    link = link.strip()
    if not link or link.startswith(("#", "//")) or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", link):
        return None
    path = urllib.parse.unquote(re.split(r"[?#]", link)[0])
    if not path:
        return None
    base = "" if path.startswith("/") else posixpath.dirname(source)
    target = posixpath.normpath(posixpath.join(base, path.lstrip("/")))
    if target.startswith("../../") and target.split("/")[2] in GITHUB_PAGES:
        return None
    return target


def tags(text):
    """(line number, tag) for each open gap; a tag may hold brackets and code spans."""
    masked, found = prose(text), []
    for m in re.finditer(r"\[(?:partial|not-implemented):", masked):
        depth, end = 0, None
        for i in range(m.start(), len(masked)):
            depth += {"[": 1, "]": -1}.get(masked[i], 0)
            if depth == 0:
                end = i + 1
                break
        if end is None:
            end = (masked.find("\n", m.start()) + 1 or len(masked) + 1) - 1
        found.append((text.count("\n", 0, m.start()) + 1, " ".join(text[m.start():end].split())))
    return found


def check_docs(files, read):
    """files: every path in the tree. read: path -> text. Returns findings by kind."""
    files = set(files)
    folders = {""} | {"/".join(f.split("/")[:n]) for f in files for n in range(1, f.count("/") + 1)}
    pages = sorted(f for f in files if f.lower().endswith(".md"))
    graph, broken, gaps = {}, [], []
    for page in pages:
        text = read(page)
        graph[page] = set()
        for link in links(text):
            target = resolve(page, link)
            if target is None:
                continue
            target = "" if target == "." else target
            if target in folders:
                graph[page].add(posixpath.join(target, "README.md"))
            elif target in files:
                graph[page].add(target)
            else:
                broken.append(f"{page} -> {link}")
        if page.startswith("owl/"):
            gaps += [f"{page}:{line} {tag}" for line, tag in tags(text)]

    def reachable(roots, within=""):
        seen, todo = set(), [r for r in roots if r in graph]
        while todo:
            page = todo.pop()
            if page not in seen:
                seen.add(page)
                todo += [t for t in graph[page] if t in graph and t.startswith(within)]
        return seen

    # A spec file must be linked from the spec itself; any other page, from there or the README.
    spec = reachable(["owl/product.md"], within="owl/")
    anywhere = reachable(["owl/product.md", "README.md"])
    orphans = [p for p in pages if p not in {"README.md", "owl/product.md"} | OPENED_BY_NAME
               and p not in (spec if p.startswith("owl/") else anywhere)]
    missing = [] if "owl/product.md" in files else ["owl/product.md"]
    return {"missing spec": missing, "broken link": sorted(set(broken)),
            "orphan": orphans, "gap": gaps}


# --- Reading GitHub ---------------------------------------------------------

class Unread(Exception):
    pass


def get(path):
    request = urllib.request.Request("https://api.github.com" + path, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "omnicompile-audit"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        limited = error.code in (403, 429) and error.headers.get("X-RateLimit-Remaining") == "0"
        raise Unread("GitHub's hourly limit for anonymous reads is used up" if limited
                     else f"GitHub answered {error.code} for {path}") from None
    except (OSError, ValueError) as error:
        raise Unread(f"no usable answer for {path}: {error}") from None


def get_all(path):
    items, page = [], 1
    while True:
        batch = get(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def covered():
    return sorted(r["name"] for r in get_all(f"/users/{OWNER}/repos?type=owner")
                  if r["created_at"] >= SINCE or r["name"] in ALSO)


def git(*args):
    done = subprocess.run(["git", *args], env=GIT_ENV, capture_output=True, timeout=600)
    if done.returncode:
        raise Unread(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def read_tree(url, folder):
    """Clone without checking out, so nothing from the repository lands as a file."""
    git("clone", "--quiet", "--depth", "1", "--no-checkout", url, folder)
    listing = git("-C", folder, "ls-tree", "-r", "-z", "HEAD").decode(errors="replace")
    files, links_to = [], set()
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        files.append(path)
        if not meta.startswith("100"):  # a symbolic link or submodule, not a page
            links_to.add(path)

    def read(path):
        if path in links_to:
            return ""
        return git("-C", folder, "cat-file", "blob", f"HEAD:{path}").decode(errors="replace")

    return git("-C", folder, "rev-parse", "HEAD").decode().strip(), files, read


def ci(name, branch, head):
    """(failed runs, what is not known) at the default branch's head and each open PR's head,
    going by the newest finished run of each workflow."""
    runs = get(f"/repos/{OWNER}/{name}/actions/runs?per_page=100")["workflow_runs"]
    pulls = get_all(f"/repos/{OWNER}/{name}/pulls?state=open")
    full = len(runs) >= 100  # older runs exist that this page leaves out
    found, unread = [], []
    for where, sha in [(branch, head)] + [(f"#{p['number']}", p["head"]["sha"]) for p in pulls]:
        def here(run):
            return run["head_sha"] == sha and (where != branch or run["head_branch"] == branch)

        mine = [r for r in runs if here(r)]
        # A full page can hold one workflow of this commit and leave another
        # workflow's run of the same commit off the page. Ask by commit whenever
        # the page is full, not only when this commit is missing entirely.
        if full:
            try:
                mine = [r for r in get(f"/repos/{OWNER}/{name}/actions/runs?head_sha={sha}"
                                       "&per_page=100")["workflow_runs"] if here(r)]
            except Unread as error:
                unread.append(f"CI: {where}: {error}")
        running, finished = set(), set()
        for run in sorted(mine, key=lambda r: r["created_at"], reverse=True):
            key = (run["workflow_id"], run["event"])
            if key in finished:
                continue
            if run["conclusion"] is None:
                if key not in running:
                    unread.append(f"CI: {where} {run['name']} still running")
                running.add(key)
                continue
            finished.add(key)
            if run["conclusion"] in FAILED:
                found.append(f"{where}: {run['name']} {run['conclusion']} {run['html_url']}")
    return found, unread


def audit(name, folder):
    """(commit, findings by kind, what could not be read)"""
    commit, findings, unread = None, {}, []
    try:
        commit, files, read = read_tree(f"https://github.com/{OWNER}/{name}.git", folder)
        findings = check_docs(files, read)
        branch = git("-C", folder, "symbolic-ref", "--short", "HEAD").decode().strip()
    except (Unread, subprocess.TimeoutExpired) as error:
        return commit, findings, [f"files: {error}"]
    try:
        findings["failing CI"], unread = ci(name, branch, commit)
    except Unread as error:
        unread.append(f"CI: {error}")
    return commit, findings, unread


# --- Report -----------------------------------------------------------------

def printable(text):
    return "".join(c if c.isprintable() else "?" for c in text)


def report(results, today):
    lines = [f"# audit {today}", "", "A scan older than 7 days is stale.", ""]
    for name, (commit, findings, unread) in results.items():
        lines.append(f"## {name} {(commit or '')[:12]}".rstrip())
        lines.append("")
        rows = [f"- **unread**: {u}" for u in unread]
        for kind in ("failing CI", "missing spec", "broken link", "orphan", "gap"):
            rows += [f"- **{kind}**: {item}" for item in findings.get(kind, [])]
        lines += [printable(r) for r in rows] or ["- nothing found"]
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("repo", nargs="*", help="repository names; default: every covered one")
    names = parser.parse_args().repo
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", name):
            parser.error(f"not a repository name: {name}")
    try:
        names = names or covered()
    except Unread as error:
        print(f"could not list the repositories: {error}", file=sys.stderr)
        return 2
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        for name in names:
            print(f"reading {name}", file=sys.stderr)
            results[name] = audit(name, os.path.join(temp, name))
    print(report(results, datetime.date.today().isoformat()))
    if any(unread for _, _, unread in results.values()):
        return 2
    return int(any(any(f.values()) for _, f, _ in results.values()))


if __name__ == "__main__":
    sys.exit(main())
