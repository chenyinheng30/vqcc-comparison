"""Compare two unpacked VQCC submissions and report all verification results."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import geometric_mean

_VERIFIERS = {
    "invsqrt": {
        "module": "vqcc_comparison.verifiers.invsqrt.verify_submission_invsqrt",
        "target": "invsqrt.kmb",
    },
    "dqi": {
        "module": "vqcc_comparison.verifiers.dqi.verify_submission_dqi",
        "target": "dqi.kmb",
    },
    "dfthcsos": {
        "module": "vqcc_comparison.verifiers.dfthcsos.verify",
        "target": "dfthcsos",
    },
}


def _run_verifier(
    module: str,
    target: str,
    directory: Path | None = None,
) -> dict:
    command = [sys.executable, "-m", module, target]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        cwd=directory,
    )

    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        returncode = completed.returncode
        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()
        detail = f"===stdout===\n{stdout}\n===stderr===\n{stderr}"
        return {
            "status": "FAIL",
            "error": f"{module} exited with {returncode}: \n{detail}",
        }


def _verify(directory: Path) -> dict[str, dict]:
    return {
        task: _run_verifier(**setting, directory=directory)
        for task, setting in _VERIFIERS.items()
    }


def _verify_score(report: dict) -> float | None:
    if report.get("status") != "PASS":
        return None
    try:
        cost = float(report["score"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return cost if math.isfinite(cost) and cost > 0 else None


def _compare_score(
    baseline: dict[str, dict], submission: dict[str, dict]
) -> tuple[dict[str, float], float | None]:
    ratios = {}
    for task in _VERIFIERS:
        reference = _verify_score(baseline[task])
        candidate = _verify_score(submission[task])
        if reference is None or candidate is None:
            continue
        ratio = reference / candidate
        if math.isfinite(ratio) and ratio > 0:
            ratios[task] = ratio
    score = None
    if len(ratios) == len(_VERIFIERS):
        score = geometric_mean(ratios.values())
    return ratios, score


def compare(baseline: str | Path, submission: str | Path) -> dict:
    """Return both sets of full verifier reports, valid cost ratios and total score.

    The overall score is None unless all three cost ratios are available.
    A verifier that fails to produce a report is recorded as a FAIL entry.
    """
    reference = _verify(Path(baseline))
    candidate = _verify(Path(submission))
    ratios, score = _compare_score(reference, candidate)
    return {
        "baseline": reference,
        "submission": candidate,
        "ratios": ratios,
        "score": score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    report = compare(args.baseline, args.submission)
    print(json.dumps(report, indent=2))
    if report["score"] is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
