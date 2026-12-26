"""Command-line entry point (`python -m demos`) running all 13 comparative `Conserver` demos.

Discovers every numbered demo script (`01_*.py` through `13_*.py`), schedules them across
available CUDA GPUs (or runs sequentially on a single worker), formats per-demo terminal
cards, and prints a unified side-by-side scorecard comparing each matched standard baseline
against `Conserver`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import pathlib
import queue
import subprocess
import sys
import time

import torch

from demos.benchmark_metrics import format_ascii_table

_HEADLINE_PREFIX = "__CONSERVER_HEADLINE__::"
_BASELINES_PREFIX = "__CONSERVER_BASELINES__::"
_CARD_WIDTH = 120


# ---------------------------------------------------------------------------
# Demo Card Output Formatting and Headline Extraction
# ---------------------------------------------------------------------------


def _is_hub_progress_noise(line: str) -> bool:
    """Returns True for transient HuggingFace Hub download/generation lines hidden from cards."""
    stripped = line.lstrip()
    return (
        "unauthenticated requests to the HF Hub" in line
        or stripped.startswith("Generating ")
        or stripped.startswith("Fetching ")
    )


def _format_card_status_line(
    idx_1based: int,
    total: int,
    title: str,
    status: str,
    elapsed_s: float,
) -> str:
    """Formats a 120-column card header pairing `[idx / total] Title` with `[STATUS  Xs]`."""
    left_label = f"[{idx_1based:02d} / {total:02d}] {title}"
    right_badge = f"[{status}  {elapsed_s:5.1f}s]"
    pad_spaces = max(2, _CARD_WIDTH - len(left_label) - len(right_badge))
    return left_label + (" " * pad_spaces) + right_badge


def _postprocess_demo_output(
    raw_out: str,
    idx_1based: int,
    total: int,
    status: str,
    elapsed_s: float,
    fallback_stem: str,
) -> tuple[str, str, str]:
    """Formats a demo card header with `[idx / total]` + `[STATUS Xs]` and extracts its summary headline."""
    raw_lines = raw_out.rstrip().splitlines()
    headline = ""
    kept_lines: list[str] = []
    card_title = fallback_stem
    header_replaced = False

    for line in raw_lines:
        if _is_hub_progress_noise(line):
            continue
        if line.startswith(_BASELINES_PREFIX):
            continue
        if line.startswith(_HEADLINE_PREFIX):
            headline = line[len(_HEADLINE_PREFIX) :].strip()
            continue
        if not header_replaced and line.startswith("[") and "] " in line:
            close_bracket_idx = line.index("] ")
            card_title = line[close_bracket_idx + 2 :].strip()
            kept_lines.append(_format_card_status_line(idx_1based, total, card_title, status, elapsed_s))
            header_replaced = True
        else:
            kept_lines.append(line)

    if not header_replaced:
        top_rule = "=" * _CARD_WIDTH
        sub_rule = "-" * _CARD_WIDTH
        status_line = _format_card_status_line(idx_1based, total, fallback_stem, status, elapsed_s)
        kept_lines = [top_rule, status_line, sub_rule, *kept_lines]

    return "\n".join(kept_lines), card_title, headline


def _extract_baseline_summary(raw_out: str) -> str:
    """Extracts the `Baseline (+ HF Ref)` summary tag emitted by `format_demo_card`."""
    for line in raw_out.splitlines():
        if line.startswith(_BASELINES_PREFIX):
            return line[len(_BASELINES_PREFIX) :].strip()
    return "Standard Baseline"


# ---------------------------------------------------------------------------
# Multi-GPU Subprocess Suite Runner and Summary Scorecard
# ---------------------------------------------------------------------------


def _build_demo_command(
    script_path: pathlib.Path,
    skip_pretrained: bool,
    steps: int | None,
) -> list[str]:
    """Constructs the Python subprocess command line for a single numbered demo script."""
    cmd = [sys.executable, str(script_path)]
    if skip_pretrained:
        cmd.append("--skip_pretrained")
    if steps is not None:
        cmd.extend(["--steps", str(int(steps))])
    return cmd


def run_all_demos(
    skip_pretrained: bool = False,
    parallel_gpus: bool = True,
    steps: int | None = None,
) -> int:
    """Runs all numbered comparative demos (`01`..`13`) and prints the suite scorecard.

    Each demo script runs in an isolated subprocess so random seeds, GPU memory, and
    optional HuggingFace reference models never cross-contaminate between experiments.
    Returns `0` when every demo exits cleanly and `1` if any demo reports a failure.
    """
    demos_dir = pathlib.Path(__file__).resolve().parent
    python_root = demos_dir.parent
    demo_scripts = sorted(path for path in demos_dir.glob("[01]*.py") if path.is_file())
    total_demos = len(demo_scripts)

    detected_gpus = torch.cuda.device_count() if (parallel_gpus and torch.cuda.is_available()) else 0
    num_workers = max(1, detected_gpus)

    base_env = dict(os.environ)
    existing_pythonpath = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = (
        f"{python_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(python_root)
    )
    base_env["CONSERVER_SUITE_RUNNER"] = "1"

    gpu_id_pool: queue.Queue[int] = queue.Queue()
    for gpu_id in range(num_workers):
        gpu_id_pool.put(gpu_id)

    def _run_single_demo(indexed_script: tuple[int, pathlib.Path]) -> tuple[int, str, int, float, str]:
        idx_1based, script_path = indexed_script
        assigned_gpu = gpu_id_pool.get()
        try:
            worker_env = dict(base_env)
            if detected_gpus > 1:
                worker_env["CUDA_VISIBLE_DEVICES"] = str(assigned_gpu)
            cmd = _build_demo_command(script_path, skip_pretrained=skip_pretrained, steps=steps)
            start_time = time.perf_counter()
            completed = subprocess.run(
                cmd,
                cwd=str(python_root),
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            elapsed_s = time.perf_counter() - start_time
            return idx_1based, script_path.stem, completed.returncode, elapsed_s, completed.stdout or ""
        finally:
            gpu_id_pool.put(assigned_gpu)

    suite_start = time.perf_counter()
    indexed_scripts = [(idx + 1, script_path) for idx, script_path in enumerate(demo_scripts)]
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        suite_results = list(executor.map(_run_single_demo, indexed_scripts))

    failure_count = 0
    scorecard_rows: list[tuple[str, str, str, str, str, str]] = []
    for idx_1based, stem, return_code, elapsed_s, raw_out in suite_results:
        status_label = "PASS" if return_code == 0 else "FAIL"
        if return_code != 0:
            failure_count += 1
        baseline_summary = _extract_baseline_summary(raw_out)
        card_text, card_title, headline = _postprocess_demo_output(
            raw_out, idx_1based, total_demos, status_label, elapsed_s, stem
        )
        if idx_1based > 1:
            print("", flush=True)
        print(card_text, flush=True)
        scorecard_rows.append(
            (
                f"{idx_1based:02d}",
                card_title,
                baseline_summary,
                f"[{status_label}]",
                f"{elapsed_s:.1f}s",
                headline if headline else stem,
            )
        )

    suite_elapsed_s = time.perf_counter() - suite_start
    passed_count = total_demos - failure_count
    worker_summary = f"across {detected_gpus} GPUs" if detected_gpus > 1 else "single worker"

    print("\n" + "=" * _CARD_WIDTH, flush=True)
    print(
        f"Conserver Comparative Demo Summary  "
        f"({passed_count}/{total_demos} passed in {suite_elapsed_s:.1f}s wall-clock, {worker_summary})",
        flush=True,
    )
    print("-" * _CARD_WIDTH, flush=True)
    print(
        format_ascii_table(
            headers=("#", "Demo", "Matched Baseline (+ HF Ref)", "Status", "Time", "Key Takeaway (Baseline -> Conserver)"),
            rows=scorecard_rows,
            alignments=(">", "<", "<", "<", ">", "<"),
            indent="  ",
        ),
        flush=True,
    )
    print("=" * _CARD_WIDTH, flush=True)
    return 1 if failure_count > 0 else 0


# ---------------------------------------------------------------------------
# Command-Line Interface
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Parses CLI flags (`--skip_pretrained`, `--sequential`, `--steps`) and runs the demo suite."""
    parser = argparse.ArgumentParser(
        description="Run the 13 comparative Conserver demos and print the summary scorecard."
    )
    parser.add_argument(
        "--skip_pretrained",
        action="store_true",
        help="Skip downloading and profiling external HuggingFace reference checkpoints.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run demos one at a time instead of fanning out across multiple visible GPUs.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override the per-demo training step budget for quick smoke checks or extended runs.",
    )
    args = parser.parse_args(argv)
    raise SystemExit(
        run_all_demos(
            skip_pretrained=args.skip_pretrained,
            parallel_gpus=not args.sequential,
            steps=args.steps,
        )
    )


if __name__ == "__main__":
    main()
