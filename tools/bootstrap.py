"""Install the three project CLIs without CUDA; optionally run the CPU suites."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv", help="Virtual environment to create or reuse.")
    parser.add_argument("--test", action="store_true", help="Also install CPU PyTorch and run all CPU tests.")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("Python 3.11+ is required (3.12 is recommended).")
    target = args.venv.absolute()
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(target)

    def run(*command: str, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
        subprocess.run([str(python), *command], cwd=cwd, env=env, check=True)

    run("-m", "pip", "install", "-e", f"{ROOT}[hf,openai,dashboard,dev]",
        "-e", f"{ROOT / 'tools/dataset_task_labeler'}[api,dev]",
        "-e", str(ROOT / "tools/dataset_unchunker"))
    run("-m", "pip", "check")
    for module in ("corpus2instruct", "dataset_task_labeler", "dataset_unchunker"):
        run("-m", module, "--help")
    if args.test:
        # The topic-map tests use torch on CPU. Keep CUDA and vLLM optional.
        run("-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch>=2.6,<3")
        test_env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
        for directory in (ROOT, ROOT / "tools/dataset_task_labeler", ROOT / "tools/dataset_unchunker"):
            run("-m", "pytest", "-m", "not gpu", cwd=directory, env=test_env)
    print(f"Pronto: {python} -m corpus2instruct --help")


if __name__ == "__main__":
    main()
