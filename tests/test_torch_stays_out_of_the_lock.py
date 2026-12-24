"""torch stays out of `pyproject.toml` and `uv.lock`.

The default install is torch-free: embeddings run on fastembed (ONNX). The
legacy sentence-transformers backend is opt-in, and its two packages are kept
in `requirements-hf-embeddings.txt`, outside the project metadata.

They used to be a dependency-group. A group is never installed by default, but
uv resolves every group into `uv.lock`, so with torch in a group:

- every lock update that re-resolved had to read PyTorch's package index, a
  host an ordinary build environment has no other reason to reach;
- the lock carried torch, sentence-transformers and eight packages that only
  they need, and Dependabot proposed bumps for them although nothing installs
  or tests them;
- on Linux the lock was one misplaced source pin away from the CUDA build and
  its roughly 2 GB of nvidia-* wheels.

These tests fail when torch comes back by any route: a dependency, an extra, a
group, a source pin, a package index, or a requirement of some new dependency.
If one fails on a dependency bump, the new version pulls torch: pin or replace
that dependency, do not relax the test.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
OPT_IN_FILE = "requirements-hf-embeddings.txt"

# The legacy backend and what marks a torch install. nvidia-* and triton are
# what PyPI's CUDA build of torch brings along on Linux.
_BANNED = {"torch", "torchvision", "torchaudio", "triton", "sentence-transformers"}
_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_banned(name: str) -> bool:
    name = _normalize(name)
    return name in _BANNED or name.startswith("nvidia-")


def _is_pytorch_host(url: str) -> bool:
    """True for an index served by pytorch.org, judged by host name, not by substring."""
    host = (urlsplit(url).hostname or "").lower()
    return host == "pytorch.org" or host.endswith(".pytorch.org")


def _requirement_names(requirements: list) -> set[str]:
    """Package names from a list of requirement strings.

    A dependency-group may also hold `{include-group = "..."}` tables; those
    name no package and are skipped.
    """
    names = set()
    for requirement in requirements:
        if isinstance(requirement, str) and (match := _REQUIREMENT_NAME.match(requirement)):
            names.add(_normalize(match.group(1)))
    return names


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _code_lines(path: Path) -> list[str]:
    """Lines that do something: comments may mention the opt-in file by name."""
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]


def test_the_lock_holds_no_torch_package() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    found = sorted({pkg["name"] for pkg in lock["package"] if _is_banned(pkg["name"])})
    assert not found, (
        f"uv.lock resolves {found}. Something declared in pyproject.toml pulls the "
        f"torch stack; it belongs in {OPT_IN_FILE} or nowhere."
    )


def test_the_lock_names_no_pytorch_index() -> None:
    assert "pytorch.org" not in (ROOT / "uv.lock").read_text(encoding="utf-8"), (
        "uv.lock takes a package from PyTorch's index, so every lock update "
        "would have to reach that host again"
    )


def test_pyproject_declares_no_torch_requirement() -> None:
    data = _pyproject()
    declared: dict[str, set[str]] = {
        "project.dependencies": _requirement_names(data["project"].get("dependencies", [])),
    }
    for extra, requirements in data["project"].get("optional-dependencies", {}).items():
        declared[f"extra '{extra}'"] = _requirement_names(requirements)
    for group, requirements in data.get("dependency-groups", {}).items():
        declared[f"dependency-group '{group}'"] = _requirement_names(requirements)

    offenders = {
        where: sorted(name for name in names if _is_banned(name))
        for where, names in declared.items()
        if any(_is_banned(name) for name in names)
    }
    assert not offenders, (
        f"pyproject.toml declares {offenders}. Anything declared there, in any extra "
        f"or group, is resolved into uv.lock. Put it in {OPT_IN_FILE} instead."
    )


def test_pyproject_has_no_torch_source_or_pytorch_index() -> None:
    uv = _pyproject().get("tool", {}).get("uv", {})
    sources = sorted(name for name in uv.get("sources", {}) if _is_banned(name))
    assert not sources, f"[tool.uv.sources] pins {sources}, which only matters if torch is locked"
    indexes = [index.get("url", "") for index in uv.get("index", [])]
    assert not [url for url in indexes if _is_pytorch_host(url)], (
        "[[tool.uv.index]] lists PyTorch's index, which only matters if torch is locked"
    )


def test_the_opt_in_file_holds_the_legacy_backend() -> None:
    names = _requirement_names(_code_lines(ROOT / OPT_IN_FILE))
    assert names == {"sentence-transformers", "torch"}, names


def test_the_installer_adds_the_backend_only_on_request_and_as_cpu_torch() -> None:
    # Continuation lines joined, so one shell command is one line.
    installer = "\n".join(_code_lines(ROOT / "install.sh")).replace("\\\n", " ")
    assert "WANT_HF_EMBEDDINGS=0" in installer, "the legacy backend must stay off by default"
    install = re.search(r"uv pip install[^\n]*", installer)
    assert install, "install.sh no longer installs the opt-in file with `uv pip install`"
    command = install.group(0)
    assert OPT_IN_FILE in command, command
    # Without it, Linux gets PyPI's CUDA build and about 2 GB of nvidia-* wheels.
    assert "--torch-backend cpu" in command, command
    # Without the lock's versions as constraints, the resolver may move packages
    # the lock pins under the rest of the install.
    assert re.search(r"-c\s+\S+", command), command


def test_nothing_automated_installs_the_legacy_backend() -> None:
    """CI, the image build and the Makefile never install or resolve it.

    That is deliberate: the backend is a few hundred megabytes, needs a host
    nothing else needs, and is not what ships.
    """
    automated = [
        *sorted((ROOT / ".github" / "workflows").glob("*.yml")),
        ROOT / "Dockerfile",
        ROOT / "Makefile",
        ROOT / "docker-compose.yml",
    ]
    forbidden = (OPT_IN_FILE, "--hf-embeddings", "--all-groups", "--torch-backend")
    offenders = [
        f"{path.relative_to(ROOT)}: {line.strip()}"
        for path in automated
        for line in _code_lines(path)
        if any(token in line for token in forbidden)
    ]
    assert not offenders, offenders
