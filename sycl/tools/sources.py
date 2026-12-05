#!/usr/bin/env python3
"""The files maya's build adds to its libraries after their add_library() calls: target_sources() in CMakeLists.txt
and in the glm-dsa family's registration files (cmake/glm_dsa.cmake and cmake/glm_dsa.d/*.cmake), read as this
port's build evaluates them. This project compiles those libraries too, so a file the CUDA build adds to one of them
is a file the port needs: reading the add_library() calls alone missed every file the engine gets this way (46).

The port is a GPU backend, so MAYA_ENABLE_CUDA holds and MAYA_ENABLE_HIP does not (what the HIP build adds for
itself is not taken), MAYA_BUILD_TESTS does not (the port registers the tests it has), MAYA_QWEN4MOE_ONLY does not
(the Qwen4 MoE engine alone, cmake/qwen4moe.cmake: an engine this port does not build, and maya's file returns under
it before any source of the port's libraries is added), and TARGET x holds for the
targets the caller names, which are the ones this project has. A condition on the way to a target_sources() call of
one of them is evaluated whole; one this reader cannot, it stops with the file and the line, because the other way to
meet one is to skip what it guards. No include() is followed: the registration files are the caller's to name, each
one included by CMakeLists.txt at its top level, and every other include() of a file under cmake/ has to be named
with the reason it is skipped, so that a new registration family is read here, not overlooked. The same holds for a
target: a target_sources() in a registration file for a library this project does not have stops the reader unless
it is named with --other-target and the reason: a library not ported, a test program, a library whose sources this
project lists itself (maya_mmq was overlooked that way, and the program did not link).

    sources.py <maya's root> --read cmake/glm_dsa.cmake --read cmake/glm_dsa.d \\
              --skip cmake/hip_backend.cmake="<why>" --other-target maya_mmq="<why>" --target maya_engine [--target ...]
prints one "<target><TAB><file>" line per source, in the order the build adds them."""
import argparse
import collections.abc
import pathlib
import re
import sys
from typing import Any

SOURCE = re.compile(r"src/[\w/.\-]+\.(?:cu|cpp|c)$")
KEYWORDS = ("PRIVATE", "PUBLIC", "INTERFACE", "SYSTEM")
# the options of maya's build as this port's build answers them; one not here, on the way to a source, stops the reading
HOLDS = {"MAYA_ENABLE_CUDA": True, "MAYA_ENABLE_HIP": False, "MAYA_ENABLE_METAL": False, "MAYA_BUILD_TESTS": False,
         "MAYA_QWEN4MOE_ONLY": False, "MSVC": False, "WIN32": False}
QUOTED_OR_COMMENT = re.compile(r'"(?:[^"\\]|\\.)*"|#[^\n]*')


# ("call", Call), or ("if", Call, [(its condition, or None for else(), [Statement]), ...])
Statement = tuple[Any, ...]


class Call:
    """A command invocation: its name, the text between its parentheses (without comments), its file and line."""

    def __init__(self, name: str, args: str, path: pathlib.Path, line: int):
        self.name, self.args, self.path, self.line = name, args, path, line


def uncommented(text: str) -> str:
    """The text without its comments: a # to the end of its line, outside quoted strings."""
    return QUOTED_OR_COMMENT.sub(lambda m: m.group(0) if m.group(0).startswith('"') else " ", text)


def calls(text: str, path: pathlib.Path) -> list[Call]:
    """Every command invocation of a CMake file, in order."""
    out, i, n, line = [], 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line, i = line + 1, i + 1
        elif c.isspace():
            i += 1
        elif c == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif c.isalpha() or c == "_":
            start, j = line, i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            name = text[i:j]
            while j < n and text[j] in " \t":
                j += 1
            if j >= n or text[j] != "(":
                sys.exit(f"{path}:{line}: '{name}' is a word this reader does not find a command after")
            depth, k = 1, j + 1
            while k < n and depth:
                d = text[k]
                if d == '"':
                    k += 1
                    while k < n and text[k] != '"':
                        k += 2 if text[k] == "\\" else 1
                else:
                    depth += d == "("
                    depth -= d == ")"
                k += 1
            if depth:
                sys.exit(f"{path}:{start}: {name}() is not closed")
            out.append(Call(name, uncommented(text[j + 1:k - 1]), path, start))
            i, line = k, start + text[j:k].count("\n")
        else:
            sys.exit(f"{path}:{line}: '{c}' is not how a command of a CMake file starts")
    return out


def tree(cs: list[Call], i: int, targets: frozenset[str], stop: frozenset[str] = frozenset()) -> tuple[list[Statement], int]:
    """The statements from cs[i] up to a command in `stop` at this level (not consumed), and the index of that
    command: ("call", c), or ("if", c, [(its condition, its statements), ...]), the condition None for else(). A
    function's or a macro's body is left out, so one that adds sources to a target of this port would not be
    followed: that is refused."""
    out = []
    while i < len(cs) and cs[i].name not in stop:
        c = cs[i]
        if c.name == "if":
            branches, cond, i = [], c.args, i + 1
            while True:
                body, i = tree(cs, i, targets, frozenset({"elseif", "else", "endif"}))
                branches.append((cond, body))
                if i >= len(cs) or cs[i].name == "endif":
                    break
                cond = cs[i].args if cs[i].name == "elseif" else None
                i += 1
            if i >= len(cs):
                sys.exit(f"{c.path}:{c.line}: if() without its endif()")
            out.append(("if", c, branches))
            i += 1
        elif c.name in ("function", "macro"):
            end, depth, j = "end" + c.name, 1, i + 1
            while j < len(cs) and depth:
                depth += cs[j].name == c.name
                depth -= cs[j].name == end
                j += 1
            if depth:
                sys.exit(f"{c.path}:{c.line}: {c.name}() without its {end}()")
            for d in cs[i + 1:j]:
                if d.name == "target_sources" and is_one(d.args.split()[:1], targets):
                    sys.exit(f"{d.path}:{d.line}: target_sources({d.args.split()[0]}) inside a {c.name}(): this reader "
                             "does not follow calls of one")
            i = j
        else:
            out.append(("call", c))
            i += 1
    if stop and i >= len(cs):
        sys.exit(f"{cs[0].path}: an if() of this file is not closed")
    return out, i


class Return(Exception):
    """A return() met on the way: the file it is in is at its end, as CMake ends an included one."""


def is_one(words: list[str], choices: collections.abc.Container[str]) -> bool:
    """Whether `words` is the one word `choices` holds."""
    return len(words) == 1 and words[0] in choices


class Reader:
    def __init__(self, root: pathlib.Path, targets: frozenset[str]):
        self.root, self.targets = root, targets
        self.trees: dict[pathlib.Path, list[Statement]] = {}
        self.added: list[tuple[str, str]] = []
        self.needed: set[str] = set()       # the lists that target_sources() calls of this port's targets name

    def read(self, path: pathlib.Path) -> list[Statement]:
        if path not in self.trees:
            self.trees[path], _ = tree(calls(path.read_text(encoding="utf-8-sig"), path), 0, self.targets)
            self.needed |= self.named_lists(self.trees[path])
        return self.trees[path]

    def named_lists(self, stmts: list[Statement]) -> set[str]:
        """The ${...} lists that the target_sources() calls of this port's targets name in these statements, under
        whatever conditions: a set() of one of them is on the way to a source."""
        names = set()
        for s in stmts:
            if s[0] == "if":
                for _, body in s[2]:
                    names |= self.named_lists(body)
            elif s[0] == "call" and s[1].name == "target_sources" and is_one(s[1].args.split()[:1], self.targets):
                names |= {w[2:-1] for w in s[1].args.split()[1:] if w.startswith("${")}
        return names

    def included(self, c: Call) -> str | None:
        """The path under maya's root that an include() names by a literal path, else None."""
        name = c.args.split()[:1]
        if not name or name[0].startswith("$<") or "${" in name[0][2:]:
            return None
        name = re.sub(r"^\$\{CMAKE_CURRENT_(?:SOURCE|LIST)_DIR\}/", "", name[0])
        return name if not name.startswith("$") else None

    def leads_to_sources(self, s: Statement) -> bool:
        """Whether a statement is on the way to a file of a target of this port: a target_sources() of one, a set()
        of a list such a call names, or a return() (which ends the file before any more of them)."""
        if s[0] == "call":
            c = s[1]
            return (c.name == "target_sources" and is_one(c.args.split()[:1], self.targets)) or c.name == "return" \
                or (c.name == "set" and is_one(c.args.split()[:1], self.needed))
        return any(self.leads_to_sources(x) for _, body in s[2] for x in body)

    def holds(self, c: Call, cond: str) -> bool:
        """An if()'s or an elseif()'s condition, by HOLDS and the targets of this port."""
        tokens = re.findall(r"\(|\)|[^\s()]+", cond)
        at = 0

        def take() -> str:
            nonlocal at
            if at >= len(tokens):
                sys.exit(f"{c.path}:{c.line}: if({cond.strip()}) ends early")
            at += 1
            return tokens[at - 1]

        def either() -> bool:
            v = both()
            while at < len(tokens) and tokens[at] == "OR":
                take()
                w = both()
                v = v or w
            return v

        def both() -> bool:
            v = negated()
            while at < len(tokens) and tokens[at] == "AND":
                take()
                w = negated()
                v = v and w
            return v

        def negated() -> bool:
            if at < len(tokens) and tokens[at] == "NOT":
                take()
                return not negated()
            return atom()

        def atom() -> bool:
            t = take()
            if t == "(":
                v = either()
                if take() != ")":
                    sys.exit(f"{c.path}:{c.line}: if({cond.strip()}) has an unclosed parenthesis")
                return v
            if t == "TARGET":
                return take() in self.targets
            if t in HOLDS:
                return HOLDS[t]
            sys.exit(f"{c.path}:{c.line}: this reader cannot evaluate if({cond.strip()}), which guards a "
                     "target_sources() call of " + ", ".join(sorted(self.targets)) + ": say what it holds for this "
                     "port in sycl/tools/sources.py")

        v = either()
        if at != len(tokens):
            sys.exit(f"{c.path}:{c.line}: this reader cannot evaluate if({cond.strip()})")
        return v

    def walk(self, stmts: list[Statement], lists: dict[str, list[str]]):
        """The statements of one file as the build takes them; `lists`: the set() lists seen before in it."""
        for s in stmts:
            if not self.leads_to_sources(s):
                continue
            if s[0] == "if":
                for cond, body in s[2]:
                    if cond is None or self.holds(s[1], cond):
                        self.walk(body, lists)
                        break
                continue
            c = s[1]
            words = c.args.split()
            if c.name == "return":
                raise Return
            if c.name == "set":
                lists[words[0]] = [w for w in words[1:] if SOURCE.search(w)]
                continue
            target = words[0]
            for w in words[1:]:
                if w in KEYWORDS:
                    continue
                if w.startswith("${"):
                    if w[2:-1] not in lists:
                        sys.exit(f"{c.path}:{c.line}: target_sources({target}) names {w}, a list this reader did not "
                                 "see set()")
                    self.added += [(target, f) for f in lists[w[2:-1]]]
                elif SOURCE.search(w):
                    self.added.append((target, w))
                else:
                    sys.exit(f"{c.path}:{c.line}: this reader does not take '{w}' of target_sources({target})")


def under_cmake(path: str | None) -> str | None:
    """`path` as maya's root names it when it is a file under its cmake/ folder, else None."""
    if path is None:
        return None
    return path if path.startswith("cmake/") and not path[6:].startswith(("/", ".")) else None


def named_includes(stmts: list[Statement], reader: "Reader") -> list[str]:
    """Every include() under cmake/ in these statements, under whatever conditions, by the path it names."""
    out = []
    for s in stmts:
        if s[0] == "if":
            for _, body in s[2]:
                out += named_includes(body, reader)
        elif s[1].name == "include" and (name := under_cmake(reader.included(s[1]))) is not None:
            out.append(name)
    return out


def unnamed_target(path: pathlib.Path, targets: frozenset[str], others: dict[str, str]) -> None:
    """Stop at a target_sources() of a registration file for a target that is neither one of this port's nor in
    `others`, wherever the call stands: everything such a file adds belongs to this engine."""
    for c in calls(path.read_text(encoding="utf-8-sig"), path):
        if c.name != "target_sources":
            continue
        first = c.args.split()[:1]
        if first and not is_one(first, targets) and first[0] not in others:
            sys.exit(f"{c.path}:{c.line}: target_sources({first[0]}), a library of maya's build this project does not "
                     f"have or read: name it with --other-target and the reason ({first[0]}=\"<why>\")")


def added_sources(root: pathlib.Path, targets: frozenset[str], read: list[str], skip: dict[str, str],
                  others: list[str]) -> list[tuple[str, str]]:
    """[(target, file)]: what maya's build adds to the targets of `targets`, in order: from the root build file, then
    from the registration files of `read` (a folder: its *.cmake by name). Every include() under cmake/ in the root
    build file is in `read` or in `skip`, and each file of `read` is included there at its top level."""
    root = root.resolve()
    reasons = dict(entry.split("=", 1) for entry in others)
    reader = Reader(root, targets)
    top = reader.read(root / "CMakeLists.txt")
    for name in named_includes(top, reader):
        if name not in read and name not in skip:
            sys.exit(f"CMakeLists.txt includes {name}, which this project neither reads nor says why it skips it: a "
                     "file that adds sources must be read (--read), or named with --skip and the reason")
    unconditional = [name for s in top if s[0] == "call" and s[1].name == "include"
                     and (name := under_cmake(reader.included(s[1]))) is not None]
    for name in read:
        if (root / name).is_file() and name not in unconditional:
            sys.exit(f"CMakeLists.txt does not include {name} at its top level: this reader takes a registration file "
                     "only as an unconditional include of the root build file")
    files = [root / "CMakeLists.txt"]
    for name in read:
        path = root / name
        files += sorted(path.glob("*.cmake")) if path.is_dir() else [path]
    for path in files:
        if not path.is_file():
            sys.exit(f"{path} is not a file: the registration files this project reads must exist")
        if path != files[0]:
            unnamed_target(path, targets, reasons)
        try:
            reader.walk(reader.read(path), {})
        except Return:
            pass
    return reader.added


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="the files maya's build adds to its libraries after add_library()")
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("--read", action="append", default=[], help="a registration file, or a folder of them")
    parser.add_argument("--skip", action="append", default=[], metavar="FILE=WHY",
                        help="a file under cmake/ that maya's build includes and that adds nothing to the targets named")
    parser.add_argument("--other-target", action="append", default=[], metavar="TARGET=WHY",
                        help="a target a registration file adds to and this project does not read: not ported, a test, "
                             "a library whose sources this project lists itself - with the reason")
    parser.add_argument("--target", action="append", required=True, help="a library this project has, by maya's name")
    a = parser.parse_args(argv)
    for target, source in added_sources(a.root, frozenset(a.target), a.read, dict(s.split("=", 1) for s in a.skip),
                                         a.other_target):
        print(f"{target}\t{source}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
