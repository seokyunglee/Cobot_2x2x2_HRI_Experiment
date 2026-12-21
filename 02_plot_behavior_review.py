"""Plot review figures for cluster-based shoulder behavior labels.

The script never reclassifies behavior. It reads Final_* fields from the CSVs
created by 01_auto_label_behavior.py, so manual edits are reflected immediately.
Final_Start_Row and Final_End_Row are authoritative for plotting; seconds are
looked up again from the corresponding raw trial.
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


SHOULDER_SUFFIX = "_shoulder_angle_timeseries_per_trial.csv"
LABEL_DIR_NAME = "01_behavior_labels_cluster_v1"
OUTPUT_DIR_NAME = "02_behavior_review_cluster_v1"

Y_MIN_DEG = 0
Y_MAX_DEG = 160
SHOW_TARGET = False

ALLOWED_LABELS = {"Work", "Rest", "Transition", "Speech_Wait"}
CONDITION_ORDER = [1, 2, 3, 4, 5]
CONDITION_LABELS = {
    1: "Cond1 System-LLM",
    2: "Cond2 System-Rule",
    3: "Cond3 Worker-LLM",
    4: "Cond4 Worker-Rule",
    5: "Cond5 Control",
}
LABEL_HATCH = {
    "Work": "",
    "Rest": "////",
    "Transition": "\\\\\\\\",
    "Speech_Wait": "....",
    "Unlabeled": "xxxx",
}
LABEL_COLORS = {
    "Work": "#0072B2",
    "Rest": "#009E73",
    "Transition": "#E69F00",
    "Speech_Wait": "#CC79A7",
    "Unlabeled": "#D55E00",
}
RAW_LINE_COLOR = "#20242B"
FLAG_COLOR = "#D62728"

SHOULDER_PATTERN = re.compile(
    r"^(?P<participant>.+?)_Cond(?P<condition>[1-5])_(?P<condition_name>.+?)"
    r"_shoulder_angle_timeseries_per_trial\.csv$",
    flags=re.IGNORECASE,
)


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def choose_root_folder() -> Path | None:
    script = r"""
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Select the HRI folder containing raw data and behavior labels'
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


def visible_time_runs(times: np.ndarray, valid: np.ndarray) -> list[tuple[float, float]]:
    indices = np.flatnonzero(valid & np.isfinite(times))
    if len(indices) == 0:
        return []

    finite_times = times[np.isfinite(times)]
    positive_steps = np.diff(finite_times)
    positive_steps = positive_steps[(positive_steps > 0.0) & (positive_steps <= 0.25)]
    cadence = float(np.median(positive_steps)) if len(positive_steps) else 0.04
    half_step = cadence / 2.0
    max_contiguous_gap = max(0.25, cadence * 3.0)

    raw_runs: list[tuple[int, int]] = []
    start = int(indices[0])
    previous = start
    for raw_index in indices[1:]:
        index = int(raw_index)
        if index != previous + 1 or times[index] - times[previous] > max_contiguous_gap:
            raw_runs.append((start, previous))
            start = index
        previous = index
    raw_runs.append((start, previous))

    return [
        (max(0.0, float(times[start]) - half_step), float(times[end]) + half_step)
        for start, end in raw_runs
    ]


def shoulder_file_map(root: Path) -> dict[tuple[str, int], Path]:
    candidates: dict[tuple[str, int], list[Path]] = {}
    for path in root.rglob(f"*{SHOULDER_SUFFIX}"):
        if LABEL_DIR_NAME in path.parts or OUTPUT_DIR_NAME in path.parts:
            continue
        match = SHOULDER_PATTERN.match(path.name)
        if match:
            key = (match.group("participant"), int(match.group("condition")))
            candidates.setdefault(key, []).append(path.resolve())

    result: dict[tuple[str, int], Path] = {}
    for key, paths in candidates.items():
        paths = sorted(set(paths))
        direct = [path for path in paths if path.parent == root]
        if len(direct) == 1:
            result[key] = direct[0]
            continue
        depths = {path: len(path.relative_to(root).parts) for path in paths}
        minimum_depth = min(depths.values())
        shallowest = [path for path, depth in depths.items() if depth == minimum_depth]
        if len(shallowest) == 1:
            result[key] = shallowest[0]
    return result


def get_source_path(
    participant: str,
    condition_num: int,
    raw_map: dict[tuple[str, int], Path],
) -> tuple[Path | None, str]:
    source_path = raw_map.get((participant, condition_num))
    if source_path is None:
        return None, f"shoulder file missing or ambiguous: {participant}, Cond{condition_num}"
    return source_path, ""


def get_edited_mask(rows: pd.DataFrame) -> pd.Series:
    auto_start = pd.to_numeric(rows["Auto_Start_Row"], errors="coerce")
    auto_end = pd.to_numeric(rows["Auto_End_Row"], errors="coerce")
    final_start = pd.to_numeric(rows["Final_Start_Row"], errors="coerce")
    final_end = pd.to_numeric(rows["Final_End_Row"], errors="coerce")
    return (
        (rows["Auto_Label"].astype(str) != rows["Final_Label"].astype(str))
        | (auto_start != final_start)
        | (auto_end != final_end)
    )


def validate_row_intervals(segment_rows: pd.DataFrame, trial_row_count: int) -> list[str]:
    warnings: list[str] = []
    if segment_rows.empty:
        return ["No behavior segments"]

    rows = segment_rows.copy()
    rows["Final_Start_Row"] = pd.to_numeric(rows["Final_Start_Row"], errors="coerce")
    rows["Final_End_Row"] = pd.to_numeric(rows["Final_End_Row"], errors="coerce")
    if rows[["Final_Start_Row", "Final_End_Row"]].isna().any().any():
        return ["Final row boundary is not numeric"]

    invalid_label = ~rows["Final_Label"].astype(str).isin(ALLOWED_LABELS)
    if invalid_label.any():
        bad_labels = sorted(rows.loc[invalid_label, "Final_Label"].astype(str).unique())
        warnings.append(f"Invalid Final_Label: {bad_labels}")

    starts = rows["Final_Start_Row"].astype(int).to_numpy()
    ends = rows["Final_End_Row"].astype(int).to_numpy()
    if np.any(starts < 1) or np.any(ends > trial_row_count):
        warnings.append(f"Final row boundary outside 1..{trial_row_count}")
        return warnings
    if np.any(ends < starts):
        warnings.append("Final_End_Row is smaller than Final_Start_Row")
        return warnings

    coverage = np.zeros(trial_row_count, dtype=int)
    for start, end in zip(starts, ends):
        coverage[start - 1 : end] += 1
    missing_count = int(np.sum(coverage == 0))
    overlap_count = int(np.sum(coverage > 1))
    if missing_count:
        warnings.append(f"Rows not covered by Final intervals: {missing_count}")
    if overlap_count:
        warnings.append(f"Rows covered by multiple Final intervals: {overlap_count}")
    return warnings


def draw_final_spans(
    ax,
    rows: pd.DataFrame,
    times: np.ndarray,
    visible_ranges: list[tuple[float, float]],
) -> None:
    if rows.empty or not visible_ranges:
        return

    for _, row in rows.iterrows():
        start_value = pd.to_numeric(pd.Series([row.get("Final_Start_Row")]), errors="coerce").iloc[0]
        end_value = pd.to_numeric(pd.Series([row.get("Final_End_Row")]), errors="coerce").iloc[0]
        if pd.isna(start_value) or pd.isna(end_value):
            continue
        start = int(start_value) - 1
        end = int(end_value) - 1
        if start < 0 or end >= len(times) or end < start:
            continue

        label = str(row.get("Final_Label", "Unlabeled"))
        if label not in ALLOWED_LABELS:
            label = "Unlabeled"
        left = float(times[start])
        right = float(times[end])
        if not math.isfinite(left) or not math.isfinite(right):
            continue

        for visible_left, visible_right in visible_ranges:
            span_left = max(left, visible_left)
            span_right = min(right, visible_right)
            if span_right <= span_left:
                continue
            ax.axvspan(
                span_left,
                span_right,
                facecolor=LABEL_COLORS[label],
                edgecolor=LABEL_COLORS[label],
                alpha=0.22,
                hatch=LABEL_HATCH.get(label, ""),
                linewidth=0.0,
            )


def finite_median(rows: pd.DataFrame, column: str) -> float:
    if column not in rows.columns:
        return math.nan
    value = pd.to_numeric(rows[column], errors="coerce").median()
    return float(value) if pd.notna(value) else math.nan


def trial_review_reasons(rows: pd.DataFrame) -> list[str]:
    reasons: list[str] = []
    if "Review_Flag" in rows.columns and rows["Review_Flag"].map(as_bool).any():
        if "Review_Reason" in rows.columns:
            for value in rows["Review_Reason"].dropna().astype(str):
                for reason in value.split(";"):
                    reason = reason.strip()
                    if reason and reason not in reasons:
                        reasons.append(reason)
        if not reasons:
            reasons.append("AUTO_REVIEW")
    return reasons


def plot_participant(
    participant: str,
    labels: pd.DataFrame,
    raw_map: dict[tuple[str, int], Path],
    output_path: Path,
) -> list[dict[str, object]]:
    fig, axes = plt.subplots(5, 5, figsize=(24, 18), sharey=True, squeeze=False)
    warning_rows: list[dict[str, object]] = []

    for row_index, condition_num in enumerate(CONDITION_ORDER):
        for column_index, trial_num in enumerate(range(1, 6)):
            ax = axes[row_index, column_index]
            subset = labels[
                (pd.to_numeric(labels["Condition_Num"], errors="coerce") == condition_num)
                & (pd.to_numeric(labels["Trial_Num"], errors="coerce") == trial_num)
            ].copy()

            if subset.empty:
                ax.text(0.5, 0.5, "No trial data", ha="center", va="center", transform=ax.transAxes)
                ax.set_ylim(Y_MIN_DEG, Y_MAX_DEG)
                ax.set_xticks([])
                if column_index == 0:
                    ax.set_ylabel(CONDITION_LABELS[condition_num])
                if row_index == 0:
                    ax.set_title(f"Trial {trial_num}")
                continue

            source_path, source_warning = get_source_path(
                participant, condition_num, raw_map
            )
            if source_path is None:
                ax.text(0.5, 0.5, source_warning, ha="center", va="center", transform=ax.transAxes)
                warning_rows.append(
                    {
                        "Participant_ID": participant,
                        "Condition_Num": condition_num,
                        "Trial_Num": trial_num,
                        "Warning_Type": "STRUCTURE",
                        "Warning": source_warning,
                    }
                )
                continue

            raw = pd.read_csv(source_path, encoding="utf-8-sig")
            trial_values = pd.to_numeric(raw["Trial_Num"], errors="coerce")
            trial = raw[trial_values == trial_num].copy().sort_values("Elapsed_Time_s").reset_index(drop=True)
            if trial.empty:
                ax.text(0.5, 0.5, "Raw trial missing", ha="center", va="center", transform=ax.transAxes)
                continue

            times = pd.to_numeric(trial["Elapsed_Time_s"], errors="coerce").to_numpy(float)
            angles = pd.to_numeric(trial["Shoulder_Angle_deg"], errors="coerce").to_numpy(float)
            visibility = np.array(
                [as_bool(value) for value in trial.get("Visibility_OK", pd.Series(True, index=trial.index))],
                dtype=bool,
            )
            valid = visibility & np.isfinite(times) & np.isfinite(angles)
            visible_ranges = visible_time_runs(times, valid)
            display_angles = np.where(valid, angles, np.nan)

            draw_final_spans(ax, subset, times, visible_ranges)
            ax.plot(times, display_angles, color=RAW_LINE_COLOR, linewidth=0.90, alpha=0.90)

            if SHOW_TARGET and "Target_Shoulder_Angle_deg" in trial.columns:
                target = pd.to_numeric(trial["Target_Shoulder_Angle_deg"], errors="coerce").median()
                if pd.notna(target):
                    ax.axhline(float(target), linestyle="--", linewidth=0.9, color="#666666")

            structural_warnings = validate_row_intervals(subset, len(trial))
            auto_reasons = trial_review_reasons(subset)
            for warning in structural_warnings:
                warning_rows.append(
                    {
                        "Participant_ID": participant,
                        "Condition_Num": condition_num,
                        "Trial_Num": trial_num,
                        "Warning_Type": "STRUCTURE",
                        "Warning": warning,
                    }
                )
            for reason in auto_reasons:
                warning_rows.append(
                    {
                        "Participant_ID": participant,
                        "Condition_Num": condition_num,
                        "Trial_Num": trial_num,
                        "Warning_Type": "AUTO_REVIEW",
                        "Warning": reason,
                    }
                )

            low_median = finite_median(subset, "Low_Cluster_Median_deg")
            high_median = finite_median(subset, "High_Cluster_Median_deg")
            separation = finite_median(subset, "Cluster_Separation_D")
            edited_count = int(get_edited_mask(subset).sum())
            result = str(subset.get("Trial_Result", pd.Series([""])).iloc[0])
            stop_reason = str(subset.get("Stop_Reason", pd.Series([""])).iloc[0])

            annotation_lines = [f"segments={len(subset)} | edits={edited_count} | {result}"]
            if all(math.isfinite(value) for value in (low_median, high_median, separation)):
                annotation_lines.append(
                    f"Low={low_median:.1f}  High={high_median:.1f}  D={separation:.1f}"
                )
            if stop_reason and stop_reason.lower() != "nan":
                annotation_lines.append(f"stop={stop_reason}")
            ax.text(
                0.02,
                0.98,
                "\n".join(annotation_lines),
                ha="left",
                va="top",
                fontsize=6.8,
                transform=ax.transAxes,
                bbox={"facecolor": "white", "alpha": 0.68, "edgecolor": "none", "pad": 1.5},
            )

            if auto_reasons or structural_warnings:
                reason_text = "; ".join(auto_reasons + structural_warnings)
                if len(reason_text) > 78:
                    reason_text = reason_text[:75] + "..."
                ax.text(
                    0.02,
                    0.71,
                    f"CHECK: {reason_text}",
                    ha="left",
                    va="top",
                    fontsize=6.5,
                    color=FLAG_COLOR,
                    transform=ax.transAxes,
                    bbox={"facecolor": "white", "alpha": 0.80, "edgecolor": FLAG_COLOR, "pad": 1.5},
                )
                for spine in ax.spines.values():
                    spine.set_color(FLAG_COLOR)
                    spine.set_linewidth(1.8)

            trial_end = float(np.nanmax(times)) if np.isfinite(times).any() else 10.0
            x_max = max(10.0, math.ceil(trial_end / 10.0) * 10.0)
            ax.set_xlim(0.0, x_max)
            ax.set_ylim(Y_MIN_DEG, Y_MAX_DEG)
            ax.set_yticks(np.arange(Y_MIN_DEG, Y_MAX_DEG + 1, 20))
            ax.grid(True, alpha=0.18)
            if row_index == 0:
                ax.set_title(f"Trial {trial_num}")
            if column_index == 0:
                ax.set_ylabel(CONDITION_LABELS[condition_num] + "\nAngle (deg)")
            if row_index == 4:
                ax.set_xlabel("Elapsed time (s)")

    legend_handles = [
        Line2D([0], [0], color=RAW_LINE_COLOR, linewidth=1.2, label="Raw angle"),
        *[
            Patch(
                facecolor=LABEL_COLORS[label],
                edgecolor=LABEL_COLORS[label],
                alpha=0.22,
                hatch=LABEL_HATCH[label],
                label=label.replace("_", " "),
            )
            for label in ("Work", "Rest", "Transition", "Speech_Wait")
        ],
        Patch(facecolor="white", edgecolor=FLAG_COLOR, linewidth=1.8, label="Review flagged"),
    ]
    fig.suptitle(
        f"Participant {participant} - Cluster-based behavior review",
        y=0.995,
        fontsize=16,
        fontweight="bold",
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.976),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    # Saving directly over a PNG that is being previewed can fail on Windows.
    # Render to a sibling file first, then replace the completed image in one
    # operation so the existing review figure is never left half-written.
    temporary_path = output_path.with_name(f"{output_path.stem}.__writing__.png")
    try:
        fig.savefig(temporary_path, dpi=180)
        temporary_path.replace(output_path)
    finally:
        plt.close(fig)
        temporary_path.unlink(missing_ok=True)
    return warning_rows


def main() -> None:
    root = choose_root_folder()
    if root is None:
        print("No folder selected. Exiting.")
        return
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")

    label_dir = root / LABEL_DIR_NAME
    if not label_dir.exists():
        raise FileNotFoundError(f"Behavior-label folder not found: {label_dir}")

    output_dir = root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_map = shoulder_file_map(root)

    label_files = sorted(label_dir.glob("*_behavior_segments.csv"))
    if not label_files:
        print(f"No *_behavior_segments.csv files found in: {label_dir}")
        return

    all_warnings: list[dict[str, object]] = []
    for label_path in label_files:
        participant = label_path.name.removesuffix("_behavior_segments.csv")
        labels = pd.read_csv(label_path, encoding="utf-8-sig")
        required = {
            "Condition_Num", "Trial_Num",
            "Auto_Start_Row", "Auto_End_Row", "Auto_Label",
            "Final_Start_Row", "Final_End_Row", "Final_Label", "Review_Status",
        }
        missing = required - set(labels.columns)
        if missing:
            print(f"[ERROR] {label_path.name}: missing columns {sorted(missing)}")
            continue

        output_path = output_dir / f"{participant}_behavior_review.png"
        warnings = plot_participant(participant, labels, raw_map, output_path)
        all_warnings.extend(warnings)
        print(f"[WRITE] {output_path}")

    print("\nDone")
    print(f"- Participant review figures: {len(label_files)}")
    print(f"- Review/structure warning rows shown in figures: {len(all_warnings)}")
    print(f"- Review folder: {output_dir}")
    print("- Edit Final_Start_Row, Final_End_Row, Final_Label, Review_Status, and Review_Note, then rerun this script.")


if __name__ == "__main__":
    main()
