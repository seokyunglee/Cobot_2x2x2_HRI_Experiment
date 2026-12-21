"""Build the final-label trial-level analysis dataset.

Inputs are discovered below a user-selected HRI root folder:

* ``*_shoulder_angle_timeseries_per_trial.csv``
* ``*_experiment_raw_data_per_trial.csv``
* ``01_behavior_labels_cluster_v1/*_behavior_segments.csv``

The behavior segment boundaries are row-based and inclusive.  They are mapped
back to the sorted shoulder time-series rows.  Durations are never calculated
as ``frame_count / assumed_fps``; each usable row contributes its recorded
``Dt_s``.  Visibility-invalid rows and time gaps larger than 0.25 seconds are
kept as unobserved time and are not credited to a behavior.

The output has one row per Participant x Condition x Trial.  This module
assumes Stage 1 review is complete and uses only the Final_* boundaries and
Final_Label.  It does not inspect or report review workflow state.
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


SHOULDER_SUFFIX = "_shoulder_angle_timeseries_per_trial.csv"
EXPERIMENT_RAW_SUFFIX = "_experiment_raw_data_per_trial.csv"
LABEL_DIR_NAME = "01_behavior_labels_cluster_v1"
OUTPUT_DIR_NAME = "03_trial_level_master"
MASTER_FILENAME = "trial_level_master.csv"
VALIDATION_FILENAME = "trial_level_master_validation.csv"
READABLE_FILENAME = "trial_level_master_readable.xlsx"

MAX_TRUSTED_DT_S = 0.25
LOW_VISIBILITY_WARNING_RATIO = 0.80
RAW_TASK_TIME_TOLERANCE_S = 1.0
ALLOWED_LABELS = {"Work", "Rest", "Transition", "Speech_Wait"}

CONDITION_INFO = {
    1: ("Cond1 System-LLM", "System", "LLM"),
    2: ("Cond2 System-Rule", "System", "Rule"),
    3: ("Cond3 Worker-LLM", "Worker", "LLM"),
    4: ("Cond4 Worker-Rule", "Worker", "Rule"),
    5: ("Cond5 Control", "Control", "Control"),
}

SHOULDER_PATTERN = re.compile(
    r"^(?P<participant>.+?)_Cond(?P<condition>[1-5])_.+?"
    r"_shoulder_angle_timeseries_per_trial\.csv$",
    flags=re.IGNORECASE,
)
EXPERIMENT_RAW_PATTERN = re.compile(
    r"^(?P<participant>.+?)_Cond(?P<condition>[1-5])_.+?"
    r"_experiment_raw_data_per_trial\.csv$",
    flags=re.IGNORECASE,
)


MASTER_COLUMNS = [
    "Participant_ID", "Condition_Num", "Condition", "Leadership", "Adjustment", "Trial_Num",
    "Trial_Result", "Trial_Completed", "Is_Abandoned", "Stop_Reason",
    "Raw_Row_Count", "Total_Duration_s", "Usable_Observed_Time_s", "Unobserved_Time_s",
    "Visibility_Coverage", "Visibility_False_Row_Ratio", "NaN_Angle_Row_Ratio",
    "Large_Time_Gap_Count", "Large_Time_Gap_s", "Unlabeled_Observed_Time_s",
    "Label_Structure_OK", "QC_Warning",
    "Task_Time_Excluding_Observed_Speech_Wait_s",
    "Work_Time_s", "Rest_Time_s", "Transition_Time_s", "Speech_Wait_Time_s",
    "Rest_Ratio_of_Observed", "Rest_Ratio_of_WorkRest", "Rest_Count",
    "Mean_Rest_Duration_s", "Max_Rest_Duration_s", "Transition_Count",
    "Work_Usable_Row_Count", "Work_Angle_Mean_deg", "Work_Angle_Median_deg",
    "Work_Angle_SD_deg", "Work_Angle_P10_deg", "Work_Angle_P90_deg",
    "Work_Angle_P90_P10_deg",
    "Target_Angle_Median_deg", "Target_Change_Count", "Target_Signed_Error_deg",
    "Target_Absolute_Error_deg", "Work_Frame_Target_MAE_deg",
    "Risk_Shoulder_Threshold_deg", "Work_Risk_Time_s", "Work_Risk_Ratio",
    "Work_Safe_Band_Time_s", "Work_Safe_Band_Ratio",
    "Raw_Logged_Task_Time_s", "Raw_vs_Rebuilt_Task_Time_Diff_s",
    "Raw_Logged_Avg_RULA_Proxy", "Raw_Logged_Max_RULA_Proxy",
    "Raw_Logged_RULA_High_Time_s", "Raw_Logged_RULA_High_Ratio",
    "Logged_Final_Target_Command_deg", "Robot_Command_Sent", "Is_Approved",
    "LLM_Latency_s", "Raw_Is_Invalid",
]


def choose_root_folder() -> Path | None:
    script = r"""
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Select the HRI root folder'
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


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def safe_float(value: object) -> float:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(number) if pd.notna(number) else math.nan


def parse_data_filename(path: Path, pattern: re.Pattern[str]) -> tuple[str, int] | None:
    match = pattern.match(path.name)
    if match is None:
        return None
    return match.group("participant"), int(match.group("condition"))


def discover_one_file_per_condition(
    root: Path,
    suffix: str,
    pattern: re.Pattern[str],
) -> tuple[dict[tuple[str, int], Path], list[dict[str, object]]]:
    candidates: dict[tuple[str, int], list[Path]] = {}
    excluded = {LABEL_DIR_NAME, OUTPUT_DIR_NAME, "02_behavior_review_cluster_v1", "04_within_subject_results"}
    for path in root.rglob(f"*{suffix}"):
        if any(part in excluded for part in path.parts):
            continue
        parsed = parse_data_filename(path, pattern)
        if parsed is not None:
            candidates.setdefault(parsed, []).append(path.resolve())

    selected: dict[tuple[str, int], Path] = {}
    warnings: list[dict[str, object]] = []
    for key, paths in sorted(candidates.items()):
        unique_paths = sorted(set(paths))
        direct = [path for path in unique_paths if path.parent == root]
        if len(direct) == 1:
            selected[key] = direct[0]
            continue

        depths = {path: len(path.relative_to(root).parts) for path in unique_paths}
        shallowest_depth = min(depths.values())
        shallowest = [path for path, depth in depths.items() if depth == shallowest_depth]
        if len(shallowest) == 1:
            selected[key] = shallowest[0]
            if len(unique_paths) > 1:
                warnings.append(validation_row(*key, None, "WARNING", "DUPLICATE_SOURCE_COPY", str(shallowest[0])))
        else:
            warnings.append(
                validation_row(*key, None, "ERROR", "AMBIGUOUS_SOURCE_FILES", " | ".join(map(str, shallowest)))
            )
    return selected, warnings


def validation_row(
    participant: str,
    condition_num: int | None,
    trial_num: int | None,
    severity: str,
    code: str,
    detail: str,
) -> dict[str, object]:
    return {
        "Participant_ID": participant,
        "Condition_Num": condition_num,
        "Trial_Num": trial_num,
        "Severity": severity,
        "Code": code,
        "Detail": detail,
    }


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(keep):
        return math.nan
    x = values[keep]
    w = weights[keep]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cumulative = np.cumsum(w) - 0.5 * w
    cumulative /= np.sum(w)
    return float(np.interp(probability, cumulative, x))


def weighted_summary(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(keep):
        return {key: math.nan for key in ("mean", "median", "sd", "p10", "p90")}
    x = values[keep]
    w = weights[keep]
    mean = float(np.average(x, weights=w))
    variance = float(np.average((x - mean) ** 2, weights=w))
    return {
        "mean": mean,
        "median": weighted_quantile(x, w, 0.50),
        "sd": math.sqrt(max(0.0, variance)),
        "p10": weighted_quantile(x, w, 0.10),
        "p90": weighted_quantile(x, w, 0.90),
    }


def map_final_labels(
    segments: pd.DataFrame,
    row_count: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels = np.full(row_count, "", dtype=object)
    assignments = np.zeros(row_count, dtype=int)
    issues: list[str] = []

    for _, segment in segments.iterrows():
        start_value = safe_float(segment.get("Final_Start_Row"))
        end_value = safe_float(segment.get("Final_End_Row"))
        label = clean_text(segment.get("Final_Label"))
        if not math.isfinite(start_value) or not math.isfinite(end_value):
            issues.append("NONNUMERIC_FINAL_BOUNDARY")
            continue
        start = int(start_value) - 1
        end = int(end_value) - 1
        if start < 0 or end < start or end >= row_count:
            issues.append("FINAL_BOUNDARY_OUT_OF_RANGE")
            continue
        if label not in ALLOWED_LABELS:
            issues.append("INVALID_FINAL_LABEL")
            continue
        labels[start : end + 1] = label
        assignments[start : end + 1] += 1

    if bool(np.any(assignments == 0)):
        issues.append("UNLABELED_ROWS")
    if bool(np.any(assignments > 1)):
        issues.append("OVERLAPPING_FINAL_INTERVALS")
    return labels, assignments, list(dict.fromkeys(issues))


def contiguous_event_durations(
    labels: np.ndarray,
    observed_dt: np.ndarray,
    wanted_label: str,
) -> list[float]:
    durations: list[float] = []
    index = 0
    while index < len(labels):
        if labels[index] != wanted_label:
            index += 1
            continue
        start = index
        while index + 1 < len(labels) and labels[index + 1] == wanted_label:
            index += 1
        duration = float(np.sum(observed_dt[start : index + 1]))
        if duration > 0:
            durations.append(duration)
        index += 1
    return durations


def metadata_trial_row(raw_metadata: pd.DataFrame, trial_num: int) -> tuple[pd.Series | None, bool]:
    if raw_metadata.empty or "Trial_Num" not in raw_metadata.columns:
        return None, False
    trial_values = pd.to_numeric(raw_metadata["Trial_Num"], errors="coerce")
    matches = raw_metadata[trial_values == trial_num]
    if matches.empty:
        return None, False
    return matches.iloc[0], len(matches) > 1


def derive_trial_row(
    participant: str,
    condition_num: int,
    trial_num: int,
    raw_trial: pd.DataFrame,
    segments: pd.DataFrame,
    metadata: pd.Series | None,
) -> tuple[dict[str, object], list[str]]:
    raw_trial = raw_trial.sort_values("Elapsed_Time_s").reset_index(drop=True)
    row_count = len(raw_trial)
    labels, assignments, structure_issues = map_final_labels(segments, row_count)

    times = pd.to_numeric(raw_trial["Elapsed_Time_s"], errors="coerce").to_numpy(float)
    dt = pd.to_numeric(raw_trial["Dt_s"], errors="coerce").to_numpy(float)
    angles = pd.to_numeric(raw_trial["Shoulder_Angle_deg"], errors="coerce").to_numpy(float)
    targets = pd.to_numeric(
        raw_trial.get("Target_Shoulder_Angle_deg", pd.Series(np.nan, index=raw_trial.index)),
        errors="coerce",
    ).to_numpy(float)
    visibility = np.array(
        [as_bool(value) for value in raw_trial.get("Visibility_OK", pd.Series(False, index=raw_trial.index))],
        dtype=bool,
    )

    nonnegative_dt = np.where(np.isfinite(dt) & (dt >= 0), dt, 0.0)
    trusted_dt = np.where(nonnegative_dt <= MAX_TRUSTED_DT_S, nonnegative_dt, 0.0)
    pose_valid = visibility & np.isfinite(times) & np.isfinite(angles)
    recognized = np.isin(labels, list(ALLOWED_LABELS)) & (assignments == 1)
    usable = pose_valid & recognized & (trusted_dt > 0)
    observed_dt = np.where(usable, trusted_dt, 0.0)

    total_duration = float(np.sum(nonnegative_dt))
    behavior_times = {
        label: float(np.sum(observed_dt[labels == label]))
        for label in ALLOWED_LABELS
    }
    usable_time = float(sum(behavior_times.values()))
    unobserved_time = max(0.0, total_duration - usable_time)
    unlabeled_observed_time = float(
        np.sum(np.where(pose_valid & (assignments == 0), trusted_dt, 0.0))
    )

    rest_events = contiguous_event_durations(labels, observed_dt, "Rest")
    transition_events = contiguous_event_durations(labels, observed_dt, "Transition")
    work_mask = usable & (labels == "Work")
    work_weights = observed_dt[work_mask]
    work_angles = angles[work_mask]
    work_summary = weighted_summary(work_angles, work_weights)

    target_work_mask = work_mask & np.isfinite(targets)
    if np.any(target_work_mask):
        target_summary = weighted_summary(targets[target_work_mask], observed_dt[target_work_mask])
        target_median = target_summary["median"]
        frame_target_mae = float(
            np.average(
                np.abs(angles[target_work_mask] - targets[target_work_mask]),
                weights=observed_dt[target_work_mask],
            )
        )
    else:
        target_median = math.nan
        frame_target_mae = math.nan

    finite_targets = targets[np.isfinite(targets)]
    target_change_count = int(np.sum(np.abs(np.diff(finite_targets)) > 0.01)) if len(finite_targets) > 1 else 0
    signed_error = (
        work_summary["median"] - target_median
        if math.isfinite(work_summary["median"]) and math.isfinite(target_median)
        else math.nan
    )

    def meta(column: str, fallback: object = math.nan) -> object:
        if metadata is None or column not in metadata.index:
            return fallback
        return metadata.get(column, fallback)

    trial_result = clean_text(meta("Trial_Result"))
    if not trial_result:
        trial_result = clean_text(segments.get("Trial_Result", pd.Series([""])).iloc[0])
    if not trial_result and "Trial_Result" in raw_trial.columns:
        trial_result = clean_text(raw_trial["Trial_Result"].iloc[0])
    abandoned = as_bool(meta("Is_Abandoned", False))
    stop_reason = clean_text(meta("Stop_Reason")) or clean_text(
        segments.get("Stop_Reason", pd.Series([""])).iloc[0]
    )
    trial_completed = trial_result.lower() == "success" and not abandoned

    risk_threshold = safe_float(meta("Risk_Shoulder_Threshold_deg"))
    safe_min = safe_float(meta("Safe_Shoulder_Min_deg"))
    safe_max = safe_float(meta("Safe_Shoulder_Max_deg"))
    if np.any(work_mask) and math.isfinite(risk_threshold):
        risk_time = float(np.sum(observed_dt[work_mask & (angles > risk_threshold)]))
    else:
        risk_time = math.nan
    work_time = behavior_times["Work"]
    risk_ratio = risk_time / work_time if math.isfinite(risk_time) and work_time > 0 else math.nan
    if np.any(work_mask) and math.isfinite(safe_min) and math.isfinite(safe_max):
        safe_time = float(np.sum(observed_dt[work_mask & (angles >= safe_min) & (angles <= safe_max)]))
    else:
        safe_time = math.nan
    safe_ratio = safe_time / work_time if math.isfinite(safe_time) and work_time > 0 else math.nan

    visibility_coverage = usable_time / total_duration if total_duration > 0 else math.nan
    raw_logged_task_time = safe_float(meta("Task_Time_s"))
    task_time_difference = (
        total_duration - raw_logged_task_time
        if math.isfinite(raw_logged_task_time)
        else math.nan
    )
    qc: list[str] = list(structure_issues)
    if math.isfinite(visibility_coverage) and visibility_coverage < LOW_VISIBILITY_WARNING_RATIO:
        qc.append("LOW_USABLE_VISIBILITY")
    if bool(np.any(nonnegative_dt > MAX_TRUSTED_DT_S)):
        qc.append("LARGE_TIME_GAP")
    if work_time <= 0:
        qc.append("NO_USABLE_WORK_TIME")
    if math.isfinite(task_time_difference) and abs(task_time_difference) > RAW_TASK_TIME_TOLERANCE_S:
        qc.append("RAW_TASK_TIME_MISMATCH")
    qc = list(dict.fromkeys(qc))
    condition_name, leadership, adjustment = CONDITION_INFO[condition_num]
    work_rest_time = behavior_times["Work"] + behavior_times["Rest"]

    row = {
        "Participant_ID": participant,
        "Condition_Num": condition_num,
        "Condition": condition_name,
        "Leadership": leadership,
        "Adjustment": adjustment,
        "Trial_Num": trial_num,
        "Trial_Result": trial_result,
        "Trial_Completed": trial_completed,
        "Is_Abandoned": abandoned,
        "Stop_Reason": stop_reason,
        "Raw_Row_Count": row_count,
        "Total_Duration_s": total_duration,
        "Usable_Observed_Time_s": usable_time,
        "Unobserved_Time_s": unobserved_time,
        "Visibility_Coverage": visibility_coverage,
        "Visibility_False_Row_Ratio": float(np.mean(~visibility)) if row_count else math.nan,
        "NaN_Angle_Row_Ratio": float(np.mean(~np.isfinite(angles))) if row_count else math.nan,
        "Large_Time_Gap_Count": int(np.sum(nonnegative_dt > MAX_TRUSTED_DT_S)),
        "Large_Time_Gap_s": float(np.sum(nonnegative_dt[nonnegative_dt > MAX_TRUSTED_DT_S])),
        "Unlabeled_Observed_Time_s": unlabeled_observed_time,
        "Label_Structure_OK": not structure_issues,
        "QC_Warning": ";".join(qc),
        "Task_Time_Excluding_Observed_Speech_Wait_s": max(
            0.0, total_duration - behavior_times["Speech_Wait"]
        ),
        "Work_Time_s": behavior_times["Work"],
        "Rest_Time_s": behavior_times["Rest"],
        "Transition_Time_s": behavior_times["Transition"],
        "Speech_Wait_Time_s": behavior_times["Speech_Wait"],
        "Rest_Ratio_of_Observed": behavior_times["Rest"] / usable_time if usable_time > 0 else math.nan,
        "Rest_Ratio_of_WorkRest": behavior_times["Rest"] / work_rest_time if work_rest_time > 0 else math.nan,
        "Rest_Count": len(rest_events),
        "Mean_Rest_Duration_s": float(np.mean(rest_events)) if rest_events else 0.0,
        "Max_Rest_Duration_s": max(rest_events, default=0.0),
        "Transition_Count": len(transition_events),
        "Work_Usable_Row_Count": int(np.sum(work_mask)),
        "Work_Angle_Mean_deg": work_summary["mean"],
        "Work_Angle_Median_deg": work_summary["median"],
        "Work_Angle_SD_deg": work_summary["sd"],
        "Work_Angle_P10_deg": work_summary["p10"],
        "Work_Angle_P90_deg": work_summary["p90"],
        "Work_Angle_P90_P10_deg": work_summary["p90"] - work_summary["p10"]
        if math.isfinite(work_summary["p90"]) and math.isfinite(work_summary["p10"])
        else math.nan,
        "Target_Angle_Median_deg": target_median,
        "Target_Change_Count": target_change_count,
        "Target_Signed_Error_deg": signed_error,
        "Target_Absolute_Error_deg": abs(signed_error) if math.isfinite(signed_error) else math.nan,
        "Work_Frame_Target_MAE_deg": frame_target_mae,
        "Risk_Shoulder_Threshold_deg": risk_threshold,
        "Work_Risk_Time_s": risk_time,
        "Work_Risk_Ratio": risk_ratio,
        "Work_Safe_Band_Time_s": safe_time,
        "Work_Safe_Band_Ratio": safe_ratio,
        "Raw_Logged_Task_Time_s": raw_logged_task_time,
        "Raw_vs_Rebuilt_Task_Time_Diff_s": task_time_difference,
        "Raw_Logged_Avg_RULA_Proxy": safe_float(meta("Avg_RULA_Proxy")),
        "Raw_Logged_Max_RULA_Proxy": safe_float(meta("Max_RULA_Proxy")),
        "Raw_Logged_RULA_High_Time_s": safe_float(meta("RULA_High_Time_s")),
        "Raw_Logged_RULA_High_Ratio": safe_float(meta("RULA_High_Ratio")),
        "Logged_Final_Target_Command_deg": safe_float(meta("Final_Target_Shoulder_Angle_deg")),
        "Robot_Command_Sent": as_bool(meta("Robot_Command_Sent", False)),
        "Is_Approved": as_bool(meta("Is_Approved", False)),
        "LLM_Latency_s": safe_float(meta("LLM_Latency_s")),
        "Raw_Is_Invalid": as_bool(meta("Is_Invalid", False)),
    }
    return row, qc


def round_output(output: pd.DataFrame) -> pd.DataFrame:
    output = output.copy()
    for column in output.columns:
        if column.endswith("_s") or column.endswith("_deg"):
            output[column] = pd.to_numeric(output[column], errors="coerce").round(3)
        elif "Ratio" in column or column == "Visibility_Coverage":
            output[column] = pd.to_numeric(output[column], errors="coerce").round(4)
    return output


def write_readable_workbook(output: pd.DataFrame, output_path: Path) -> None:
    identifiers = [
        "Participant_ID", "Condition_Num", "Condition", "Leadership", "Adjustment",
        "Trial_Num", "Trial_Result", "Trial_Completed", "Is_Abandoned", "Stop_Reason",
    ]
    behavior_columns = identifiers + [
        "Total_Duration_s", "Task_Time_Excluding_Observed_Speech_Wait_s",
        "Work_Time_s", "Rest_Time_s", "Transition_Time_s", "Speech_Wait_Time_s",
        "Rest_Ratio_of_WorkRest", "Rest_Count", "Mean_Rest_Duration_s",
        "Max_Rest_Duration_s", "Transition_Count",
    ]
    posture_columns = identifiers[:6] + [
        "Work_Angle_Mean_deg", "Work_Angle_Median_deg", "Work_Angle_SD_deg",
        "Work_Angle_P10_deg", "Work_Angle_P90_deg", "Work_Angle_P90_P10_deg",
        "Target_Angle_Median_deg", "Target_Signed_Error_deg", "Target_Absolute_Error_deg",
        "Work_Frame_Target_MAE_deg", "Work_Risk_Time_s", "Work_Risk_Ratio",
        "Work_Safe_Band_Time_s", "Work_Safe_Band_Ratio",
    ]
    qc_columns = identifiers[:6] + [
        "Raw_Row_Count", "Total_Duration_s", "Usable_Observed_Time_s", "Unobserved_Time_s",
        "Visibility_Coverage", "Visibility_False_Row_Ratio", "NaN_Angle_Row_Ratio",
        "Large_Time_Gap_Count", "Large_Time_Gap_s", "Unlabeled_Observed_Time_s",
        "Label_Structure_OK", "QC_Warning", "Raw_Logged_Task_Time_s",
        "Raw_vs_Rebuilt_Task_Time_Diff_s",
    ]
    guide = pd.DataFrame(
        [
            ("behavior_summary", "Start here for trial time, rest frequency and completion outcomes."),
            ("posture_target_safety", "Work-only posture, target-induction error and shoulder-risk outcomes."),
            ("data_quality", "Visibility, time gaps and row-label integrity; no trial is silently deleted."),
            ("full_master", "Complete machine-readable trial-level table used by the next module."),
            ("Duration rule", "Behavior time is the sum of recorded Dt_s on visible, finite, uniquely labeled rows with Dt_s <= 0.25 s."),
            ("Unobserved time", "Total duration not credited to a behavior because visibility, time gap or label integrity was insufficient."),
            ("Target rule", "Target_Angle_Median_deg comes from the target present during that time-series trial."),
            ("Final-label rule", "Stage 1 is assumed complete; only Final_Start_Row, Final_End_Row and Final_Label are used."),
        ],
        columns=["Item", "How_to_read"],
    )

    temporary_path = output_path.with_name(f"{output_path.stem}.__writing__.xlsx")
    try:
        with pd.ExcelWriter(temporary_path, engine="openpyxl") as writer:
            guide.to_excel(writer, sheet_name="HOW_TO_READ", index=False)
            output[behavior_columns].to_excel(writer, sheet_name="behavior_summary", index=False)
            output[posture_columns].to_excel(writer, sheet_name="posture_target_safety", index=False)
            output[qc_columns].to_excel(writer, sheet_name="data_quality", index=False)
            output.to_excel(writer, sheet_name="full_master", index=False)
            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "A2"
                worksheet.auto_filter.ref = worksheet.dimensions
                for column_cells in worksheet.columns:
                    width = max(
                        len(str(cell.value)) if cell.value is not None else 0
                        for cell in column_cells
                    )
                    worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                        max(width + 2, 10), 42
                    )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    root = choose_root_folder()
    if root is None:
        print("No folder selected. Exiting.")
        return
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")

    label_dir = root / LABEL_DIR_NAME
    if not label_dir.exists():
        raise FileNotFoundError(f"Behavior label folder not found: {label_dir}")

    shoulder_map, shoulder_warnings = discover_one_file_per_condition(
        root, SHOULDER_SUFFIX, SHOULDER_PATTERN
    )
    metadata_map, metadata_warnings = discover_one_file_per_condition(
        root, EXPERIMENT_RAW_SUFFIX, EXPERIMENT_RAW_PATTERN
    )
    validation_rows = shoulder_warnings + metadata_warnings
    output_rows: list[dict[str, object]] = []

    label_files = sorted(label_dir.glob("*_behavior_segments.csv"))
    if not label_files:
        raise FileNotFoundError(f"No behavior segment CSVs found in: {label_dir}")

    for label_path in label_files:
        participant = label_path.name.removesuffix("_behavior_segments.csv")
        labels = pd.read_csv(label_path, encoding="utf-8-sig", dtype={"Participant_ID": str})
        for condition_num in sorted(pd.to_numeric(labels["Condition_Num"], errors="coerce").dropna().astype(int).unique()):
            key = (participant, condition_num)
            shoulder_path = shoulder_map.get(key)
            if shoulder_path is None:
                validation_rows.append(
                    validation_row(participant, condition_num, None, "ERROR", "SHOULDER_FILE_NOT_FOUND", "")
                )
                continue
            shoulder = pd.read_csv(shoulder_path, encoding="utf-8-sig")
            shoulder_trials = pd.to_numeric(shoulder["Trial_Num"], errors="coerce")

            metadata_path = metadata_map.get(key)
            if metadata_path is None:
                raw_metadata = pd.DataFrame()
                validation_rows.append(
                    validation_row(participant, condition_num, None, "WARNING", "RAW_METADATA_NOT_FOUND", "")
                )
            else:
                raw_metadata = pd.read_csv(metadata_path, encoding="utf-8-sig")

            condition_labels = labels[
                pd.to_numeric(labels["Condition_Num"], errors="coerce") == condition_num
            ]
            trial_numbers = sorted(
                pd.to_numeric(condition_labels["Trial_Num"], errors="coerce").dropna().astype(int).unique()
            )
            for trial_num in trial_numbers:
                raw_trial = shoulder[shoulder_trials == trial_num].copy()
                segments = condition_labels[
                    pd.to_numeric(condition_labels["Trial_Num"], errors="coerce") == trial_num
                ].copy()
                if raw_trial.empty:
                    validation_rows.append(
                        validation_row(participant, condition_num, trial_num, "ERROR", "RAW_TRIAL_NOT_FOUND", "")
                    )
                    continue
                metadata, duplicate_metadata = metadata_trial_row(raw_metadata, trial_num)
                if metadata is None:
                    validation_rows.append(
                        validation_row(participant, condition_num, trial_num, "WARNING", "TRIAL_METADATA_NOT_FOUND", "")
                    )
                if duplicate_metadata:
                    validation_rows.append(
                        validation_row(participant, condition_num, trial_num, "WARNING", "DUPLICATE_TRIAL_METADATA", "first row used")
                    )

                row, qc_codes = derive_trial_row(
                    participant, condition_num, trial_num, raw_trial, segments, metadata
                )
                output_rows.append(row)
                for code in qc_codes:
                    validation_rows.append(
                        validation_row(participant, condition_num, trial_num, "WARNING", code, "")
                    )

    output = pd.DataFrame(output_rows).reindex(columns=MASTER_COLUMNS)
    output = output.sort_values(["Participant_ID", "Condition_Num", "Trial_Num"]).reset_index(drop=True)
    output = round_output(output)
    validation = pd.DataFrame(
        validation_rows,
        columns=["Participant_ID", "Condition_Num", "Trial_Num", "Severity", "Code", "Detail"],
    )

    output_dir = root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = output_dir / MASTER_FILENAME
    validation_path = output_dir / VALIDATION_FILENAME
    readable_path = output_dir / READABLE_FILENAME
    output.to_csv(master_path, index=False, encoding="utf-8-sig")
    validation.to_csv(validation_path, index=False, encoding="utf-8-sig")
    write_readable_workbook(output, readable_path)

    print("Done")
    print(f"- Trial rows: {len(output)}")
    print(f"- Participants: {output['Participant_ID'].nunique()}")
    print(f"- Structurally valid trials: {int(output['Label_Structure_OK'].sum())} / {len(output)}")
    print(f"- Master: {master_path}")
    print(f"- Validation: {validation_path}")
    print(f"- Readable workbook: {readable_path}")


if __name__ == "__main__":
    main()
