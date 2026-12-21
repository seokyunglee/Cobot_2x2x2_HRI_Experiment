"""Create reviewable behavior segments from shoulder-angle time series.

The classifier is intentionally conservative about Rest:

1. Each Participant x Condition x Trial is modeled independently.
2. A two-component 1-D Gaussian mixture estimates the lower and upper
   posture groups from raw, visibility-valid shoulder angles.
3. Only high-confidence, sustained lower-posture runs become low cores.
4. The temporal order of upper cores and low cores determines behavior:

       Work -> low core -> Work       = Rest
       Work -> low core -> trial end  = Speech_Wait for completed trials
       brief excursion without a sustained low core = Transition

Visibility-invalid rows are excluded from clustering. The segment intervals
may span them so that row boundaries remain simple, but the review plot leaves
their background blank and observed duration excludes them.

This script creates automatic initial labels only. Manual edits belong in the
Final_* columns and must not be overwritten by rerunning without --overwrite.
"""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SHOULDER_SUFFIX = "_shoulder_angle_timeseries_per_trial.csv"
EXPERIMENT_RAW_SUFFIX = "_experiment_raw_data_per_trial.csv"
OUTPUT_DIR_NAME = "01_behavior_labels_cluster_v1"
# Cluster-quality gates. They prevent a one-posture trial from being forced
# into an artificial low/high behavioral split.
MIN_VALID_ROWS = 100
MAX_FIT_ROWS = 5000
BIC_GAIN_MIN = 10.0
SEPARATION_D_MIN = 2.0
MIN_COMPONENT_WEIGHT = 0.05
POSTERIOR_CONFIDENCE = 0.90
VARIANCE_FLOOR_DEG2 = 1.0

# Temporal confirmation uses raw-row counts, not elapsed seconds.
WORK_ANCHOR_ROWS = 24
LOW_ANCHOR_ROWS = 48
MAX_ANCHOR_GAP_ROWS = 4
STATE_EXIT_ROWS = 5
MAX_TRUSTED_DT_S = 0.25
REVIEW_INVALID_RUN_ROWS = 12
REVIEW_TIME_GAP_S = 1.0

SHOULDER_PATTERN = re.compile(
    r"^(?P<participant>.+?)_Cond(?P<condition>[1-5])_(?P<condition_name>.+?)"
    r"_shoulder_angle_timeseries_per_trial\.csv$",
    flags=re.IGNORECASE,
)
EXPERIMENT_RAW_PATTERN = re.compile(
    r"^(?P<participant>.+?)_Cond(?P<condition>[1-5])_(?P<condition_name>.+?)"
    r"_experiment_raw_data_per_trial\.csv$",
    flags=re.IGNORECASE,
)


@dataclass
class ClusterResult:
    status: str
    bic_gain: float = math.nan
    separation_d: float = math.nan
    low_mean: float = math.nan
    low_sd: float = math.nan
    low_weight: float = math.nan
    low_median: float = math.nan
    low_p10: float = math.nan
    low_p90: float = math.nan
    high_mean: float = math.nan
    high_sd: float = math.nan
    high_weight: float = math.nan
    high_median: float = math.nan
    high_p10: float = math.nan
    high_p90: float = math.nan
    posterior_low: np.ndarray | None = None
    posterior_high: np.ndarray | None = None

    @property
    def is_clear(self) -> bool:
        return self.status == "CLEAR_TWO_GROUPS"


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def choose_root_folder() -> Path | None:
    script = r"""
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Select the HRI folder containing shoulder and experiment raw CSV files'
$dialog.ShowNewFolderButton = $false
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Write($dialog.SelectedPath)
}
"""
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
    )
    selected = completed.stdout.strip()
    return Path(selected).resolve() if selected else None


def confirm_overwrite(output_dir: Path) -> bool:
    existing = list(output_dir.glob("*_behavior_segments.csv"))
    if not existing:
        return True
    script = rf"""
Add-Type -AssemblyName System.Windows.Forms
$message = @'
{len(existing)} existing behavior CSV files were found.

Overwrite them? This removes any manual Final_* edits.
'@
$result = [System.Windows.Forms.MessageBox]::Show(
    $message,
    'Confirm behavior-label overwrite',
    [System.Windows.Forms.MessageBoxButtons]::YesNo,
    [System.Windows.Forms.MessageBoxIcon]::Warning
)
[Console]::Write($result.ToString())
"""
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip().lower() == "yes"


def parse_shoulder_path(path: Path) -> tuple[str, int, str] | None:
    match = SHOULDER_PATTERN.match(path.name)
    if not match:
        return None
    participant = match.group("participant")
    condition_num = int(match.group("condition"))
    condition_name = f"Cond{condition_num}_{match.group('condition_name')}"
    return participant, condition_num, condition_name


def parse_experiment_raw_path(path: Path) -> tuple[str, int] | None:
    match = EXPERIMENT_RAW_PATTERN.match(path.name)
    if not match:
        return None
    return match.group("participant"), int(match.group("condition"))


def discover_shoulder_files(
    root: Path,
) -> tuple[list[Path], dict[tuple[str, int], dict[str, object]]]:
    """Select one shoulder file per participant-condition.

    The current HRI folder contains both top-level consolidated files and
    participant-folder copies. A top-level file is preferred. Otherwise the
    uniquely shallowest candidate is used; unresolved ties are skipped rather
    than silently duplicated.
    """
    candidates: dict[tuple[str, int], list[Path]] = {}
    for path in root.rglob(f"*{SHOULDER_SUFFIX}"):
        if OUTPUT_DIR_NAME in path.parts:
            continue
        parsed = parse_shoulder_path(path)
        if parsed is None:
            continue
        participant, condition_num, _ = parsed
        candidates.setdefault((participant, condition_num), []).append(path)

    selected: list[Path] = []
    discovery: dict[tuple[str, int], dict[str, object]] = {}
    for key, paths in sorted(candidates.items()):
        paths = sorted(set(path.resolve() for path in paths))
        direct = [path for path in paths if path.parent == root]
        choice: Path | None = None
        status = ""
        if len(direct) == 1:
            choice = direct[0]
            status = "TOP_LEVEL_SELECTED" if len(paths) > 1 else "UNIQUE"
        elif len(paths) == 1:
            choice = paths[0]
            status = "UNIQUE"
        else:
            depths = {
                path: len(path.relative_to(root).parts)
                for path in paths
            }
            minimum_depth = min(depths.values())
            shallowest = [path for path, depth in depths.items() if depth == minimum_depth]
            if len(shallowest) == 1:
                choice = shallowest[0]
                status = "SHALLOWEST_SELECTED"
            else:
                status = "AMBIGUOUS_SKIPPED"

        if choice is not None:
            selected.append(choice)
        discovery[key] = {
            "Selected_Shoulder_File": str(choice) if choice else "",
            "Shoulder_Candidate_Count": len(paths),
            "Shoulder_Selection_Status": status,
            "Other_Shoulder_Candidates": " | ".join(
                str(path) for path in paths if path != choice
            ),
        }
    return sorted(selected), discovery


def _normal_log_pdf(values: np.ndarray, mean: float, variance: float) -> np.ndarray:
    variance = max(float(variance), VARIANCE_FLOOR_DEG2)
    return -0.5 * np.log(2.0 * np.pi * variance) - 0.5 * (values - mean) ** 2 / variance


def _row_logsumexp(log_values: np.ndarray) -> np.ndarray:
    row_max = np.max(log_values, axis=1, keepdims=True)
    return row_max[:, 0] + np.log(np.exp(log_values - row_max).sum(axis=1))


def _fit_two_component_em(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit a deterministic two-component 1-D Gaussian mixture."""
    overall_variance = max(float(np.var(values)), VARIANCE_FLOOR_DEG2)
    initial_quantiles = ((0.10, 0.90), (0.25, 0.75), (0.35, 0.65))
    best: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None

    for lower_q, upper_q in initial_quantiles:
        means = np.quantile(values, [lower_q, upper_q]).astype(float)
        variances = np.array([overall_variance, overall_variance], dtype=float)
        weights = np.array([0.5, 0.5], dtype=float)

        for _ in range(150):
            log_probability = np.column_stack(
                [
                    np.log(max(weights[index], 1e-12))
                    + _normal_log_pdf(values, means[index], variances[index])
                    for index in range(2)
                ]
            )
            log_norm = _row_logsumexp(log_probability)
            responsibilities = np.exp(log_probability - log_norm[:, None])
            effective_n = responsibilities.sum(axis=0)
            if np.any(effective_n < 2.0):
                break

            new_weights = effective_n / len(values)
            new_means = (responsibilities * values[:, None]).sum(axis=0) / effective_n
            new_variances = (
                responsibilities * (values[:, None] - new_means) ** 2
            ).sum(axis=0) / effective_n
            new_variances = np.maximum(new_variances, VARIANCE_FLOOR_DEG2)

            change = float(np.max(np.abs(new_means - means)))
            weights, means, variances = new_weights, new_means, new_variances
            if change < 1e-6:
                break

        order = np.argsort(means)
        weights = weights[order]
        means = means[order]
        variances = variances[order]
        final_log_probability = np.column_stack(
            [
                np.log(max(weights[index], 1e-12))
                + _normal_log_pdf(values, means[index], variances[index])
                for index in range(2)
            ]
        )
        log_likelihood = float(np.sum(_row_logsumexp(final_log_probability)))
        candidate = (weights, means, variances, log_likelihood)
        if best is None or log_likelihood > best[3]:
            best = candidate

    if best is None:
        raise RuntimeError("Two-component mixture fitting failed")
    return best


def fit_posture_clusters(angles: np.ndarray, valid: np.ndarray) -> ClusterResult:
    valid_values = angles[valid]
    valid_values = valid_values[np.isfinite(valid_values)]
    posterior_low = np.full(len(angles), np.nan, dtype=float)
    posterior_high = np.full(len(angles), np.nan, dtype=float)

    if len(valid_values) < MIN_VALID_ROWS:
        return ClusterResult(
            status="TOO_FEW_VALID_ROWS",
            posterior_low=posterior_low,
            posterior_high=posterior_high,
        )

    if len(valid_values) > MAX_FIT_ROWS:
        sample_indices = np.linspace(0, len(valid_values) - 1, MAX_FIT_ROWS, dtype=int)
        fit_values = valid_values[sample_indices]
    else:
        fit_values = valid_values

    if float(np.std(fit_values)) < 1e-6:
        return ClusterResult(
            status="SINGLE_POSTURE",
            posterior_low=posterior_low,
            posterior_high=posterior_high,
        )

    weights, means, variances, two_log_likelihood = _fit_two_component_em(fit_values)

    one_mean = float(np.mean(fit_values))
    one_variance = max(float(np.var(fit_values)), VARIANCE_FLOOR_DEG2)
    one_log_likelihood = float(np.sum(_normal_log_pdf(fit_values, one_mean, one_variance)))
    sample_n = len(fit_values)
    bic_one = 2 * np.log(sample_n) - 2 * one_log_likelihood
    bic_two = 5 * np.log(sample_n) - 2 * two_log_likelihood
    bic_gain = float(bic_one - bic_two)

    separation_d = float(
        np.sqrt(2.0)
        * abs(means[1] - means[0])
        / np.sqrt(variances[0] + variances[1])
    )

    observed = angles[valid]
    observed_log_probability = np.column_stack(
        [
            np.log(max(weights[index], 1e-12))
            + _normal_log_pdf(observed, means[index], variances[index])
            for index in range(2)
        ]
    )
    observed_log_norm = _row_logsumexp(observed_log_probability)
    observed_posterior = np.exp(observed_log_probability - observed_log_norm[:, None])
    posterior_low[valid] = observed_posterior[:, 0]
    posterior_high[valid] = observed_posterior[:, 1]

    hard_low = observed_posterior[:, 0] >= observed_posterior[:, 1]
    low_values = observed[hard_low]
    high_values = observed[~hard_low]

    def quantile_or_nan(values: np.ndarray, probability: float) -> float:
        return float(np.quantile(values, probability)) if len(values) else math.nan

    clear = (
        bic_gain >= BIC_GAIN_MIN
        and separation_d >= SEPARATION_D_MIN
        and float(np.min(weights)) >= MIN_COMPONENT_WEIGHT
    )
    status = "CLEAR_TWO_GROUPS" if clear else "CLUSTER_UNCLEAR"

    return ClusterResult(
        status=status,
        bic_gain=bic_gain,
        separation_d=separation_d,
        low_mean=float(means[0]),
        low_sd=float(np.sqrt(variances[0])),
        low_weight=float(weights[0]),
        low_median=quantile_or_nan(low_values, 0.50),
        low_p10=quantile_or_nan(low_values, 0.10),
        low_p90=quantile_or_nan(low_values, 0.90),
        high_mean=float(means[1]),
        high_sd=float(np.sqrt(variances[1])),
        high_weight=float(weights[1]),
        high_median=quantile_or_nan(high_values, 0.50),
        high_p10=quantile_or_nan(high_values, 0.10),
        high_p90=quantile_or_nan(high_values, 0.90),
        posterior_low=posterior_low,
        posterior_high=posterior_high,
    )


def bridge_short_gaps(
    mask: np.ndarray,
    valid: np.ndarray,
    break_before: np.ndarray,
    max_gap_rows: int,
) -> np.ndarray:
    """Bridge short posterior-uncertain holes, never visibility/time gaps."""
    bridged = mask.copy()
    index = 0
    while index < len(mask):
        if mask[index]:
            index += 1
            continue
        start = index
        while index + 1 < len(mask) and not mask[index + 1]:
            index += 1
        end = index
        left = start - 1
        right = end + 1
        can_bridge = (
            end - start + 1 <= max_gap_rows
            and left >= 0
            and right < len(mask)
            and mask[left]
            and mask[right]
            and bool(np.all(valid[start : end + 1]))
            and not bool(np.any(break_before[start : right + 1]))
        )
        if can_bridge:
            bridged[start : end + 1] = True
        index += 1
    return bridged


def sustained_runs(
    mask: np.ndarray,
    valid: np.ndarray,
    break_before: np.ndarray,
    minimum_rows: int,
) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(mask):
        if not mask[index] or not valid[index]:
            index += 1
            continue
        start = index
        while (
            index + 1 < len(mask)
            and mask[index + 1]
            and valid[index + 1]
            and not break_before[index + 1]
        ):
            index += 1
        end = index
        if end - start + 1 >= minimum_rows:
            runs.append((start, end))
        index += 1
    return runs


def add_reason(reasons: list[str], reason: str) -> None:
    if reason and reason not in reasons:
        reasons.append(reason)


def terminal_low_label(metadata: dict[str, object], reasons: list[str]) -> str:
    result = clean_text(metadata.get("Trial_Result")).lower()
    stop_reason = clean_text(metadata.get("Stop_Reason")).lower()
    abandoned = as_bool(metadata.get("Is_Abandoned", False))

    if abandoned or "long_rest" in stop_reason:
        return "Rest"
    if result == "success" and (not stop_reason or stop_reason == "completed"):
        return "Speech_Wait"

    add_reason(reasons, "TERMINAL_LOW_AMBIGUOUS")
    return "Rest"


def group_low_runs_without_work_between(
    low_runs: list[tuple[int, int]],
    high_runs: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    groups: list[list[tuple[int, int]]] = []
    for low_run in low_runs:
        if not groups:
            groups.append([low_run])
            continue
        previous_end = groups[-1][-1][1]
        has_work_between = any(
            high_start > previous_end and high_end < low_run[0]
            for high_start, high_end in high_runs
        )
        if has_work_between:
            groups.append([low_run])
        else:
            groups[-1].append(low_run)
    return groups


def classify_sequence(
    angles: np.ndarray,
    dt: np.ndarray,
    visibility_valid: np.ndarray,
    cluster: ClusterResult,
    metadata: dict[str, object],
) -> tuple[np.ndarray, list[str]]:
    row_count = len(angles)
    labels = np.full(row_count, "Work", dtype=object)
    reasons: list[str] = []

    break_before = np.zeros(row_count, dtype=bool)
    if row_count > 1:
        break_before[1:] = dt[1:] > MAX_TRUSTED_DT_S

    if not cluster.is_clear:
        add_reason(reasons, cluster.status)
        return labels, reasons

    high_confidence = (
        visibility_valid
        & np.isfinite(cluster.posterior_high)
        & (cluster.posterior_high >= POSTERIOR_CONFIDENCE)
    )
    low_confidence = (
        visibility_valid
        & np.isfinite(cluster.posterior_low)
        & (cluster.posterior_low >= POSTERIOR_CONFIDENCE)
    )
    high_candidates = bridge_short_gaps(
        high_confidence, visibility_valid, break_before, MAX_ANCHOR_GAP_ROWS
    )
    low_candidates = bridge_short_gaps(
        low_confidence, visibility_valid, break_before, MAX_ANCHOR_GAP_ROWS
    )
    high_runs = sustained_runs(
        high_candidates, visibility_valid, break_before, WORK_ANCHOR_ROWS
    )
    low_runs = sustained_runs(
        low_candidates, visibility_valid, break_before, LOW_ANCHOR_ROWS
    )

    if not high_runs:
        add_reason(reasons, "NO_WORK_ANCHOR")

    low_groups = group_low_runs_without_work_between(low_runs, high_runs)
    has_terminal_low = False

    for group in low_groups:
        first_low_start = group[0][0]
        last_low_end = group[-1][1]
        previous_high = [run for run in high_runs if run[1] < first_low_start]
        next_high = [run for run in high_runs if run[0] > last_low_end]
        previous_work = previous_high[-1] if previous_high else None
        next_work = next_high[0] if next_high else None

        if previous_work is None:
            add_reason(reasons, "LOW_WITHOUT_PREVIOUS_WORK")

        is_terminal = next_work is None
        if is_terminal:
            has_terminal_low = True
            low_behavior = terminal_low_label(metadata, reasons)
        else:
            low_behavior = "Rest"

        for low_start, low_end in group:
            labels[low_start : low_end + 1] = low_behavior

        if previous_work is not None:
            down_start = previous_work[1] + 1
            down_end = first_low_start - 1
            if down_start <= down_end:
                labels[down_start : down_end + 1] = "Transition"

        for (_, earlier_end), (later_start, _) in zip(group, group[1:]):
            gap_start = earlier_end + 1
            gap_end = later_start - 1
            if gap_start <= gap_end:
                labels[gap_start : gap_end + 1] = "Transition"

        if next_work is not None:
            up_start = last_low_end + 1
            up_end = next_work[0] - 1
            if up_start <= up_end:
                labels[up_start : up_end + 1] = "Transition"
        elif last_low_end + 1 < row_count:
            tail_start = last_low_end + 1
            labels[tail_start:] = "Transition"

    # A clear excursion that leaves one work core and returns to another is
    # Transition even when it never becomes a sustained Rest core.
    for earlier, later in zip(high_runs, high_runs[1:]):
        gap_start = earlier[1] + 1
        gap_end = later[0] - 1
        if gap_start > gap_end:
            continue
        gap_labels = labels[gap_start : gap_end + 1]
        if np.any(gap_labels != "Work"):
            continue
        valid_gap_rows = int(np.sum(visibility_valid[gap_start : gap_end + 1]))
        if valid_gap_rows >= STATE_EXIT_ROWS:
            labels[gap_start : gap_end + 1] = "Transition"

    result = clean_text(metadata.get("Trial_Result")).lower()
    stop_reason = clean_text(metadata.get("Stop_Reason")).lower()
    abandoned = as_bool(metadata.get("Is_Abandoned", False))
    if result == "success" and not has_terminal_low:
        add_reason(reasons, "NO_TERMINAL_LOW_ON_SUCCESS")
    if (abandoned or "long_rest" in stop_reason) and not low_runs:
        add_reason(reasons, "ABANDONMENT_WITHOUT_LOW_CORE")
    if "manual" in stop_reason:
        add_reason(reasons, "MANUAL_STOP")

    label_changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    for boundary in label_changes:
        left = max(0, boundary - 5)
        right = min(row_count, boundary + 5)
        invalid = ~visibility_valid[left:right]
        longest_invalid = 0
        current_invalid = 0
        for is_invalid in invalid:
            current_invalid = current_invalid + 1 if is_invalid else 0
            longest_invalid = max(longest_invalid, current_invalid)
        has_long_time_gap = bool(np.any(dt[left:right] > REVIEW_TIME_GAP_S))
        if longest_invalid >= REVIEW_INVALID_RUN_ROWS or has_long_time_gap:
            add_reason(reasons, "VISIBILITY_GAP_NEAR_BOUNDARY")
            break

    return labels, reasons


def segment_rows_from_labels(
    participant: str,
    condition_num: int,
    trial_num: int,
    metadata: dict[str, object],
    times: np.ndarray,
    labels: np.ndarray,
    cluster: ClusterResult,
    reasons: list[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    review_flag = bool(reasons)
    review_reason = ";".join(reasons)
    start = 0
    segment_num = 1

    for index in range(1, len(labels) + 1):
        boundary = index == len(labels)
        if not boundary:
            boundary = labels[index] != labels[start]
        if not boundary:
            continue

        end = index - 1
        row = {
            "Participant_ID": participant,
            "Condition_Num": condition_num,
            "Trial_Num": trial_num,
            "Trial_Result": clean_text(metadata.get("Trial_Result")),
            "Stop_Reason": clean_text(metadata.get("Stop_Reason")),
            "Segment_ID": f"C{condition_num}_T{trial_num}_S{segment_num:03d}",
            "Auto_Start_Row": start + 1,
            "Auto_End_Row": end + 1,
            "Auto_Start_s": float(times[start]),
            "Auto_End_s": float(times[end]),
            "Auto_Label": str(labels[start]),
            "Final_Start_Row": start + 1,
            "Final_End_Row": end + 1,
            "Final_Label": str(labels[start]),
            "Cluster_Status": cluster.status,
            "Cluster_Separation_D": cluster.separation_d,
            "Low_Cluster_Median_deg": cluster.low_median,
            "High_Cluster_Median_deg": cluster.high_median,
            "Review_Flag": review_flag,
            "Review_Reason": review_reason,
            "Review_Status": "AUTO_REVIEW" if review_flag else "AUTO",
            "Review_Note": "",
        }
        rows.append(row)
        segment_num += 1
        start = index

    return rows


def load_experiment_raw_index(
    root: Path,
) -> tuple[dict[tuple[str, int, int], dict[str, object]], set[tuple[str, int, int]], list[Path]]:
    index: dict[tuple[str, int, int], dict[str, object]] = {}
    duplicates: set[tuple[str, int, int]] = set()
    files: list[Path] = []

    for path in sorted(root.rglob(f"*{EXPERIMENT_RAW_SUFFIX}")):
        parsed = parse_experiment_raw_path(path)
        if parsed is None:
            continue
        participant, condition_num = parsed
        files.append(path)
        try:
            raw = pd.read_csv(path, encoding="utf-8-sig")
        except Exception as exc:
            print(f"[RAW METADATA ERROR] {path}: {exc}")
            continue
        if "Trial_Num" not in raw.columns:
            print(f"[RAW METADATA ERROR] Missing Trial_Num: {path}")
            continue

        for _, row in raw.iterrows():
            trial_value = pd.to_numeric(pd.Series([row.get("Trial_Num")]), errors="coerce").iloc[0]
            if pd.isna(trial_value):
                continue
            trial_num = int(trial_value)
            key = (participant, condition_num, trial_num)
            metadata = {
                "Trial_Result": row.get("Trial_Result", ""),
                "Is_Abandoned": row.get("Is_Abandoned", False),
                "Stop_Reason": row.get("Stop_Reason", ""),
            }
            if key in index:
                duplicates.add(key)
            else:
                index[key] = metadata
    return index, duplicates, files


def process_shoulder_file(
    path: Path,
    metadata_index: dict[tuple[str, int, int], dict[str, object]],
    duplicate_metadata_keys: set[tuple[str, int, int]],
) -> tuple[str, list[dict[str, object]]]:
    parsed = parse_shoulder_path(path)
    if parsed is None:
        raise ValueError(f"Unsupported shoulder filename: {path.name}")
    participant, condition_num, _ = parsed

    raw = pd.read_csv(path, encoding="utf-8-sig")
    required = {"Trial_Num", "Elapsed_Time_s", "Dt_s", "Visibility_OK", "Shoulder_Angle_deg"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    output_rows: list[dict[str, object]] = []

    trial_numbers = pd.to_numeric(raw["Trial_Num"], errors="coerce")
    for trial_num in sorted(trial_numbers.dropna().astype(int).unique()):
        trial = raw[trial_numbers == trial_num].copy()
        trial = trial.sort_values("Elapsed_Time_s").reset_index(drop=True)
        if trial.empty:
            continue

        times = pd.to_numeric(trial["Elapsed_Time_s"], errors="coerce").to_numpy(float)
        dt = pd.to_numeric(trial["Dt_s"], errors="coerce").fillna(0.0).to_numpy(float)
        angles = pd.to_numeric(trial["Shoulder_Angle_deg"], errors="coerce").to_numpy(float)
        visibility = np.array([as_bool(value) for value in trial["Visibility_OK"]], dtype=bool)
        valid = visibility & np.isfinite(times) & np.isfinite(angles)

        key = (participant, condition_num, trial_num)
        metadata = dict(metadata_index.get(key, {}))
        if not clean_text(metadata.get("Trial_Result")) and "Trial_Result" in trial.columns:
            metadata["Trial_Result"] = clean_text(trial["Trial_Result"].iloc[0])
        metadata.setdefault("Is_Abandoned", False)
        metadata.setdefault("Stop_Reason", "")

        cluster = fit_posture_clusters(angles, valid)
        labels, reasons = classify_sequence(angles, dt, valid, cluster, metadata)
        if key in duplicate_metadata_keys:
            add_reason(reasons, "DUPLICATE_RAW_METADATA")
        if key not in metadata_index:
            add_reason(reasons, "RAW_METADATA_NOT_FOUND")

        segment_rows = segment_rows_from_labels(
            participant=participant,
            condition_num=condition_num,
            trial_num=trial_num,
            metadata=metadata,
            times=times,
            labels=labels,
            cluster=cluster,
            reasons=reasons,
        )
        output_rows.extend(segment_rows)
    return participant, output_rows


def main() -> None:
    root = choose_root_folder()
    if root is None:
        print("No folder selected. Exiting.")
        return
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")

    output_dir = root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    if not confirm_overwrite(output_dir):
        print("Existing behavior CSVs were protected. Exiting without changes.")
        return

    shoulder_files, _ = discover_shoulder_files(root)
    if not shoulder_files:
        print(f"No shoulder time-series files found under: {root}")
        return

    metadata_index, duplicate_metadata_keys, experiment_raw_files = load_experiment_raw_index(root)
    print(f"[INPUT] shoulder files: {len(shoulder_files)}")
    print(f"[INPUT] experiment raw files: {len(experiment_raw_files)}")

    participant_rows: dict[str, list[dict[str, object]]] = {}
    errors: list[str] = []

    for path in shoulder_files:
        try:
            participant_key, rows = process_shoulder_file(
                path, metadata_index, duplicate_metadata_keys
            )
            participant_rows.setdefault(participant_key, []).extend(rows)
            print(f"[OK] {path.name}")
        except Exception as exc:
            message = f"[ERROR] {path}: {type(exc).__name__}: {exc}"
            print(message)
            errors.append(message)

    written = 0
    for participant, rows in sorted(participant_rows.items()):
        output_path = output_dir / f"{participant}_behavior_segments.csv"
        output = pd.DataFrame(rows).sort_values(
            ["Condition_Num", "Trial_Num", "Final_Start_Row"]
        )
        output.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[WRITE] {output_path}")
        written += 1

    if errors:
        (output_dir / "auto_label_errors.txt").write_text(
            "\n".join(errors), encoding="utf-8"
        )

    print("\nDone")
    print(f"- Shoulder files processed: {len(shoulder_files) - len(errors)} / {len(shoulder_files)}")
    print(f"- Participant CSVs written: {written}")
    flagged_trials = {
        (str(row["Participant_ID"]), int(row["Condition_Num"]), int(row["Trial_Num"]))
        for rows in participant_rows.values()
        for row in rows
        if bool(row["Review_Flag"])
    }
    print(f"- Trials flagged for review: {len(flagged_trials)}")
    print(f"- Output folder: {output_dir}")


if __name__ == "__main__":
    main()
