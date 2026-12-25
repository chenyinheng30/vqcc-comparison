"""Compare two unpacked VQCC submissions and report all verification results."""

import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean

import kickmix as km

from .verifiers.dfthcsos import verify as dfthcsos
from .verifiers.dqi import verify_submission_dqi as dqi
from .verifiers.invsqrt import verify_submission_invsqrt as invsqrt


def _load_circuit(directory: Path, task: str) -> km.Circuit:
    paths = [directory / f"{task}.{ext}" for ext in ("kmb", "kmx")]
    matches = [path for path in paths if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one of {paths[0]} or {paths[1]}")
    return km.Circuit.from_file(str(matches[0]), format="auto")


def _verify_invsqrt(directory: Path) -> dict:
    circuit = _load_circuit(directory, "invsqrt")
    return invsqrt.verify(circuit, invsqrt.ProblemSpecInvSqrt.for_n_p(invsqrt.N_P))


def _verify_dqi(directory: Path) -> dict:
    circuit = _load_circuit(directory, "dqi")
    return dqi.verify(
        circuit,
        dqi.ProblemSpecDQI.benchmark_instance(),
        max_workers=dqi.DEFAULT_MAX_WORKERS,
    )


def _verify_dfthcsos(directory: Path) -> dict:
    folder = directory / "dfthcsos"
    submission = folder / "submission.npz"
    if not submission.is_file():
        raise FileNotFoundError(submission)
    return dfthcsos.verify(folder)


_VERIFIERS = {
    "invsqrt": _verify_invsqrt,
    "dqi": _verify_dqi,
    "dfthcsos": _verify_dfthcsos,
}


class ComparisonError(ExceptionGroup[Exception]):
    """Verification exceptions with the complete comparison report."""

    report: dict


def _verify(directory: Path, side: str, errors: list[Exception]) -> dict[str, dict]:
    reports = {}
    for task, verify in _VERIFIERS.items():
        try:
            reports[task] = verify(directory)
        # ruff: disable[BLE001]
        except Exception as exc:
            # ruff: enable[BLE001]
            exc.add_note(f"{side}.{task}")
            errors.append(exc)
            reports[task] = {
                "status": "FAIL",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
    return reports


def _cost(report: dict) -> float | None:
    if report.get("status") != "PASS":
        return None
    try:
        cost = float(report["score"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return cost if math.isfinite(cost) and cost > 0 else None


def _score(
    baseline: dict[str, dict], submission: dict[str, dict]
) -> tuple[dict[str, float], float | None]:
    ratios = {}
    for task in _VERIFIERS:
        reference = _cost(baseline[task])
        candidate = _cost(submission[task])
        if reference is None or candidate is None:
            continue
        ratio = reference / candidate
        if math.isfinite(ratio) and ratio > 0:
            ratios[task] = ratio
    score = geometric_mean(ratios.values()) if len(ratios) == len(_VERIFIERS) else None
    return ratios, score


def compare(baseline: str | Path, submission: str | Path) -> dict:
    """Return both sets of full verifier reports, valid cost ratios and total score.

    The overall score is None unless all three cost ratios are available.
    If loading or verification raises, finish all tasks before raising a
    ComparisonError. Its report includes a FAIL entry for each exception.
    """
    errors: list[Exception] = []
    reference = _verify(Path(baseline), "baseline", errors)
    candidate = _verify(Path(submission), "submission", errors)
    ratios, score = _score(reference, candidate)
    report = {
        "baseline": reference,
        "submission": candidate,
        "ratios": ratios,
        "score": score,
    }
    if errors:
        group = ComparisonError("Verification failed", errors)
        group.report = report
        raise group
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.baseline, args.submission)
    except ComparisonError as group:
        print(json.dumps(group.report, indent=2), flush=True)
        raise
    print(json.dumps(report, indent=2))
    if report["score"] is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
