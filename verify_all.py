#!/usr/bin/env python3
"""
verify_all.py - End-to-end verification runner for NPS_Assignment (Sections I.4 - VI.4).

For each of the six sections:
  1. Runs the section's unit tests (`python3 -m unittest ... -v`).
  2. Runs `python3 -u main.py --quick --out-dir results_quick` so existing `results/`
     CSVs, PNGs, and `hardware_info.json` files are NEVER overwritten.
  3. Captures pass/fail status, elapsed time, and tail output; continues to the
     next section even if a section fails; prints a summary table; and writes
     `verification_log.txt`.

Requirements:
  - CPU only (no GPU required; PyTorch uses CUDA only if available).
  - Internet access is NOT needed for unit tests in Sections 1-5 or --quick in
    Sections 3-4. Internet IS needed on an empty cache for first-time dataset
    download in Sections 1, 2, 5 (Fashion-MNIST via torchvision) and Section 6
    (4TU.ResearchData Dwarf Tomato `.7z` archive, extracted via `tar -xf`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List


SECTIONS = [
    {
        "id": "I.4",
        "folder": "section1_compression",
        "test_file": "test_compression.py",
        "needs_net_empty_cache": "Quick only (Fashion-MNIST)",
    },
    {
        "id": "II.4",
        "folder": "section2_residual",
        "test_file": "test_residual.py",
        "needs_net_empty_cache": "Quick only (Fashion-MNIST)",
    },
    {
        "id": "III.4",
        "folder": "section3_rl",
        "test_file": "test_rl.py",
        "needs_net_empty_cache": "No (offline GridWorld)",
    },
    {
        "id": "IV.4",
        "folder": "section4_attention",
        "test_file": "test_attention.py",
        "needs_net_empty_cache": "No (offline synthetic)",
    },
    {
        "id": "V.4",
        "folder": "section5_explainability",
        "test_file": "test_explainability.py",
        "needs_net_empty_cache": "Quick only (Fashion-MNIST; sklearn Breast Cancer built-in)",
    },
    {
        "id": "VI.4",
        "folder": "section6_agriculture",
        "test_file": "test_agri.py",
        "needs_net_empty_cache": "Tests & Quick (4TU Dwarf Tomato DOI 10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1)",
    },
]


@dataclass
class StepResult:
    section_id: str
    folder: str
    step_name: str
    command: str
    passed: bool
    returncode: int
    elapsed_sec: float
    tail_lines: List[str]
    full_output: str


def run_step(
    root_dir: str,
    section_id: str,
    folder: str,
    step_name: str,
    cmd: List[str],
    tail_count: int = 8,
) -> StepResult:
    """Execute one verification command inside `folder` without aborting on failure."""
    cwd = os.path.join(root_dir, folder)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_verify")
    env.setdefault("PYTHONUNBUFFERED", "1")
    os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)

    t0 = time.perf_counter()
    print(f"\n[{section_id} | {folder}] Running {step_name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    out = proc.stdout or ""
    lines = [ln for ln in out.splitlines() if ln.strip()]
    tail = lines[-tail_count:] if lines else ["(no output)"]
    passed = proc.returncode == 0
    status_str = "PASS" if passed else f"FAIL (rc={proc.returncode})"
    print(f"  -> {status_str} in {elapsed:.2f}s | last line: {tail[-1]}", flush=True)

    return StepResult(
        section_id=section_id,
        folder=folder,
        step_name=step_name,
        command=" ".join(cmd),
        passed=passed,
        returncode=proc.returncode,
        elapsed_sec=elapsed,
        tail_lines=tail,
        full_output=out,
    )


def format_summary_table(results: List[StepResult]) -> str:
    """Build an ASCII summary table covering every section test and --quick run."""
    header = (
        f"{'Sec':<6} {'Folder':<24} {'Step':<10} {'Status':<8} {'Time(s)':>9}  Last Output Line"
    )
    sep = "-" * 105
    rows = [sep, header, sep]
    for r in results:
        status = "PASS" if r.passed else f"FAIL({r.returncode})"
        last_ln = r.tail_lines[-1][:45] if r.tail_lines else ""
        rows.append(
            f"{r.section_id:<6} {r.folder:<24} {r.step_name:<10} {status:<8} {r.elapsed_sec:>9.2f}  {last_ln}"
        )
    rows.append(sep)
    n_pass = sum(1 for r in results if r.passed)
    total_time = sum(r.elapsed_sec for r in results)
    rows.append(f"TOTAL: {n_pass}/{len(results)} steps PASSED | Total wall time: {total_time:.2f}s")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify all 6 NPS sections (unit tests + --quick)")
    parser.add_argument(
        "--tests-only",
        action="store_true",
        help="Run only the unit tests for all 6 sections (skip --quick runs).",
    )
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable

    print("=== NPS_Assignment Verification Runner ===", flush=True)
    print(f"Python: {py}", flush=True)
    print("Note: Needs internet on empty cache ONLY for Fashion-MNIST (Sec 1,2,5 --quick) and 4TU Tomato (Sec 6).", flush=True)

    all_results: List[StepResult] = []
    for sec in SECTIONS:
        r_test = run_step(
            root_dir,
            sec["id"],
            sec["folder"],
            "unit_test",
            [py, "-B", "-m", "unittest", sec["test_file"], "-v"],
        )
        all_results.append(r_test)

        if not args.tests_only:
            r_quick = run_step(
                root_dir,
                sec["id"],
                sec["folder"],
                "quick_run",
                [py, "-B", "-u", "main.py", "--quick", "--out-dir", "results_quick"],
            )
            all_results.append(r_quick)

    table = format_summary_table(all_results)
    print("\n" + table, flush=True)

    log_path = os.path.join(root_dir, "verification_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("NPS_Assignment Verification Log\n")
        f.write(f"Python executable: {py}\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("Internet Requirements (Empty Cache):\n")
        for sec in SECTIONS:
            f.write(f"  - {sec['id']} ({sec['folder']}): {sec['needs_net_empty_cache']}\n")
        f.write("\n" + table + "\n\n")
        f.write("=== Detailed Step Logs & Output Tails ===\n")
        for r in all_results:
            f.write(f"\n--- [{r.section_id}] {r.folder} :: {r.step_name} ---\n")
            f.write(f"Command: {r.command}\n")
            f.write(f"Status: {'PASS' if r.passed else 'FAIL'} (rc={r.returncode}) | Elapsed: {r.elapsed_sec:.2f}s\n")
            f.write("Last lines:\n")
            for ln in r.tail_lines:
                f.write(f"  {ln}\n")
            f.write("\nFull captured stdout/stderr:\n")
            f.write(r.full_output)
            if not r.full_output.endswith("\n"):
                f.write("\n")

    print(f"\nSaved detailed log to: {log_path}", flush=True)
    return 0 if all(r.passed for r in all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
