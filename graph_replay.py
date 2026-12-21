"""Create one offline shoulder/robot-height graph video per trial from existing CSVs."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba_array
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator

from pose_generator import HumanAwareTcpPoseGenerator


THRESHOLD_FIELDS = ("Safe_Shoulder_Min_deg", "Safe_Shoulder_Max_deg", "Risk_Shoulder_Threshold_deg")
MAX_TRIALS = 5
SAFE_COLOR = "#3AA234"
OTHER_COLOR = "#E8BD4F"
RISK_COLOR = "#BF5952"
FUTURE_COLOR = "#CED2D6"
NO_DATA_COLOR = "#9299A1"
RISK_STRIP_WIDTH = 18
TEXT_COLOR = "#2E3339"


@dataclass(frozen=True)
class TrialSeries:
    trial_num: int
    elapsed_s: np.ndarray
    angle_deg: np.ndarray
    visible: np.ndarray


@dataclass(frozen=True)
class ConditionData:
    height_x: np.ndarray
    height_m: np.ndarray
    trial_rows: dict[int, dict[str, str]]


def _number(value: str | None, default: float = np.nan) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def load_trial_series(path: Path) -> list[TrialSeries]:
    grouped: dict[int, list[tuple[float, float, bool]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            trial_num = int(row["Trial_Num"])
            visible = str(row.get("Visibility_OK", "")).strip().lower() in {"true", "1", "yes"}
            grouped.setdefault(trial_num, []).append(
                (_number(row.get("Elapsed_Time_s"), 0.0), _number(row.get("Shoulder_Angle_deg")), visible)
            )

    result = []
    for trial_num, rows in sorted(grouped.items()):
        rows.sort(key=lambda item: item[0])
        elapsed, angle, visible = zip(*rows)
        angles = np.asarray(angle, dtype=float)
        valid = np.asarray(visible, dtype=bool) & np.isfinite(angles)
        result.append(TrialSeries(trial_num, np.asarray(elapsed), angles, valid))
    return result


def load_condition_data(path: Path) -> ConditionData:
    rows_by_trial: dict[int, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rows_by_trial[int(row["Trial_Num"])] = row
    if not rows_by_trial:
        raise ValueError(f"No trial rows found in {path}")

    rows = [rows_by_trial[number] for number in sorted(rows_by_trial)]
    initial_m = _number(rows[0].get("Prev_Z_mm")) / 1000.0
    heights = [initial_m]
    for row in rows:
        final_m = _number(row.get("Final_Z_m"))
        if not np.isfinite(final_m):
            final_m = _number(row.get("Final_Z_mm")) / 1000.0
        heights.append(final_m if np.isfinite(final_m) else heights[-1])
    return ConditionData(np.asarray([0, *sorted(rows_by_trial)], dtype=float), np.asarray(heights, dtype=float), rows_by_trial)


def smooth_visible(values: np.ndarray, visible: np.ndarray, window: int = 11) -> np.ndarray:
    """Centered moving average within visible runs; never bridge a missing-data gap."""
    result = np.full(values.shape, np.nan, dtype=float)
    start = 0
    while start < len(values):
        if not visible[start]:
            start += 1
            continue
        end = start + 1
        while end < len(values) and visible[end]:
            end += 1
        run = values[start:end]
        for index in range(len(run)):
            left = max(0, index - window // 2)
            right = min(len(run), index + window // 2 + 1)
            result[start + index] = float(np.mean(run[left:right]))
        start = end
    return result


def _segments(elapsed_s: np.ndarray, values: np.ndarray) -> np.ndarray:
    points = np.column_stack((elapsed_s, values))
    return np.stack((points[:-1], points[1:]), axis=1) if len(points) > 1 else np.empty((0, 2, 2))


def _angle_colors(angle_deg: np.ndarray | float, thresholds: tuple[float, float, float]) -> np.ndarray:
    safe_min, safe_max, risk = thresholds
    return np.select(
        [~np.isfinite(angle_deg), angle_deg >= risk, (angle_deg >= safe_min) & (angle_deg <= safe_max)],
        [NO_DATA_COLOR, RISK_COLOR, SAFE_COLOR],
        default=OTHER_COLOR,
    )


def _state_colors(series: TrialSeries, thresholds: tuple[float, float, float]) -> np.ndarray:
    return _angle_colors(np.where(series.visible, series.angle_deg, np.nan), thresholds)


def _height_segments(condition: ConditionData, trial_num: int, include_adjustment: bool = False) -> tuple[np.ndarray, list[str]]:
    """Only previous trials are evaluated; the current height and new adjustment stay gray."""
    x, heights = condition.height_x, condition.height_m
    current_tick = int(np.searchsorted(x, trial_num))
    segments, colors = [], []
    for index in range(current_tick):
        evaluated_trial = int(x[index + 1])
        color = NO_DATA_COLOR
        if evaluated_trial < trial_num:
            row = condition.trial_rows[evaluated_trial]
            thresholds = tuple(float(row[field]) for field in THRESHOLD_FIELDS)
            color = _angle_colors(_number(row.get("Representative_Shoulder_Angle_deg")), thresholds).item()
        if index > 0:
            segments.append(((x[index], heights[index - 1]), (x[index], heights[index])))
            colors.append(color)
        segments.append(((x[index], heights[index]), (x[index + 1], heights[index])))
        colors.append(color)
    if include_adjustment:
        segments.append(((x[current_tick], heights[current_tick - 1]), (x[current_tick], heights[current_tick])))
        colors.append(NO_DATA_COLOR)
    return np.asarray(segments, dtype=float).reshape(-1, 2, 2), colors


def _font_family() -> str:
    for family in ("Inter", "Segoe UI Variable", "Segoe UI", "Arial", "Pretendard", "Noto Sans KR"):
        try:
            if Path(findfont(FontProperties(family=family), fallback_to_default=False)).exists():
                return family
        except ValueError:
            continue
    return "DejaVu Sans"


def _style_axis(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#C4C9CE")
    axis.tick_params(labelsize=20, colors="#667078", width=0.7)
    axis.grid(axis="y", color="#EDF0F2", linewidth=0.7)


def render_trial_video(
    series: TrialSeries,
    condition: ConditionData,
    output_path: Path,
    fps: float = 30.0,
    hold_seconds: float = 1.0,
) -> None:
    row = condition.trial_rows[series.trial_num]
    thresholds = tuple(float(row[field]) for field in THRESHOLD_FIELDS)
    displayed = smooth_visible(series.angle_deg, series.visible)
    segments = _segments(series.elapsed_s, displayed)
    segment_times = series.elapsed_s[1:]
    # The current sample describes its preceding dt, as in ExperimentMetrics.
    state_colors = _state_colors(series, thresholds)[1:]
    safe_min, safe_max, risk = thresholds
    duration = max(float(series.elapsed_s[-1]) if len(series.elapsed_s) else 0.0, 0.05)
    motion_frames = max(1, int(np.ceil(duration * fps)))
    hold_frames = max(0, int(round(hold_seconds * fps)))
    cursor_times = np.concatenate((np.arange(motion_frames) / fps, np.full(max(1, hold_frames), duration)))

    plt.rcParams.update({"font.family": _font_family(), "font.weight": "normal",
                        "axes.titleweight": "normal", "axes.labelcolor": TEXT_COLOR})
    figure = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
    row_shift = 20.0 / figure.bbox.height
    grid = figure.add_gridspec(2, 1, height_ratios=[66, 34], hspace=0.36, left=0.085, right=0.965, top=0.90, bottom=0.09)
    timeline_grid = grid[0].subgridspec(2, 1, height_ratios=[92, 8], hspace=0.015)
    angle_axis = figure.add_subplot(timeline_grid[0])
    strip_axis = figure.add_subplot(timeline_grid[1], sharex=angle_axis)
    height_axis = figure.add_subplot(grid[1])
    strip_box = strip_axis.get_position()
    strip_axis.set_position([strip_box.x0, strip_box.y0 - 0.018 - row_shift, strip_box.width, strip_box.height])

    angle_axis.set_title(f"Shoulder Angle  |  Trial {series.trial_num:02d} / {MAX_TRIALS:02d}", loc="left", fontsize=26, color=TEXT_COLOR, pad=16)
    angle_axis.set_ylabel("Shoulder angle (deg)", fontsize=20, labelpad=16)
    angle_axis.tick_params(bottom=False, labelbottom=False)
    _style_axis(angle_axis)
    angle_axis.spines["bottom"].set_visible(False)
    angle_axis.set_ylim(0.0, 150.0)
    angle_axis.set_yticks(np.arange(0, 151, 30))
    angle_axis.set_xlim(0.0, duration)
    for threshold in (safe_min, safe_max, risk):
        angle_axis.axhline(threshold, color="#A3A9AE", linewidth=1.0, linestyle=(0, (5, 5)), zorder=0)
        angle_axis.annotate(f"{threshold:g}\N{DEGREE SIGN}", (1.0, threshold), xycoords=("axes fraction", "data"),
                            xytext=(-6, 4), textcoords="offset points", ha="right", fontsize=15, color="#667078")
    for label, center, color in (("SAFE ZONE", (safe_min + safe_max) / 2.0, SAFE_COLOR),
                                  ("RISK ZONE", (risk + 150.0) / 2.0, RISK_COLOR)):
        angle_axis.text(0.965, center, label, transform=angle_axis.get_yaxis_transform(),
                        rotation=90, ha="center", va="center", fontsize=14, color=color, zorder=4)

    valid_fill = np.isfinite(segments).all(axis=(1, 2))
    fill_segments = segments[valid_fill]
    fill_polygons = np.stack((
        np.column_stack((fill_segments[:, 0, 0], np.zeros(len(fill_segments)))),
        fill_segments[:, 0], fill_segments[:, 1],
        np.column_stack((fill_segments[:, 1, 0], np.zeros(len(fill_segments)))),
    ), axis=1)
    # Preblend with white to avoid dark seams where neighboring polygons meet.
    fill_colors = 0.90 + 0.10 * to_rgba_array(state_colors[valid_fill])[:, :3]
    fill = PolyCollection([], edgecolors="none", antialiaseds=False, zorder=0.5)
    angle_axis.add_collection(fill)
    curve = LineCollection(segments, colors=FUTURE_COLOR, linewidths=3.2, capstyle="round", zorder=2)
    angle_axis.add_collection(curve)
    figure.legend(
        handles=[Line2D([], [], color=color, linewidth=3, label=label) for label, color in
                 (("SAFE", SAFE_COLOR), ("OTHER", OTHER_COLOR), ("RISK", RISK_COLOR), ("NO DATA", NO_DATA_COLOR))],
        loc="upper right", bbox_to_anchor=(0.965, 0.98), ncol=4, fontsize=16, frameon=False,
    )
    strip_axis.set_ylabel("Shoulder\nRisk State", rotation=0, ha="right", va="center",
                          multialignment="right", fontsize=20, labelpad=22)
    strip_axis.set_ylim(0.0, 1.0)
    strip_axis.set_yticks([])
    strip_axis.set_xlabel("Trial time (s)", fontsize=20, labelpad=8)
    strip_axis.tick_params(labelsize=20, colors="#667078")
    strip_axis.spines[:].set_visible(False)
    strip_axis.axhline(0.5, color=FUTURE_COLOR, linewidth=RISK_STRIP_WIDTH, solid_capstyle="butt")
    strip_segments = _segments(series.elapsed_s, np.full(len(series.elapsed_s), 0.5))
    strip = LineCollection([], colors=state_colors, linewidths=RISK_STRIP_WIDTH, capstyle="butt", antialiaseds=False, zorder=2)
    strip_axis.add_collection(strip)
    angle_box = angle_axis.get_position()
    strip_box = strip_axis.get_position()
    cursor = Line2D([angle_box.x0, angle_box.x0], [strip_box.y0, angle_box.y1],
                    transform=figure.transFigure, color="#111111", linewidth=1.2, zorder=10)
    figure.add_artist(cursor)

    height_axis.set_title("Personalized Height", loc="left", fontsize=22, color=TEXT_COLOR, pad=10)
    height_axis.set_ylabel("Height (m)", fontsize=20, labelpad=14)
    height_axis.set_xlabel("Trial", fontsize=20, labelpad=8)
    _style_axis(height_axis)
    height_axis.set_xlim(-0.15, MAX_TRIALS + 0.15)
    # Use the experiment's floor-reference command limits, not the recorded extrema.
    pose_limits = HumanAwareTcpPoseGenerator()
    height_min, height_max = pose_limits.min_floor_height_m, pose_limits.max_floor_height_m
    height_span = height_max - height_min
    height_axis.set_ylim(height_min, height_max)
    inner_ticks = MaxNLocator(nbins=5, steps=[1, 2, 5, 10]).tick_values(height_min, height_max)
    inner_ticks = inner_ticks[(inner_ticks > height_min + height_span * 0.12) &
                              (inner_ticks < height_max - height_span * 0.12)]
    height_axis.yaxis.set_major_locator(FixedLocator(np.unique([height_min, *inner_ticks, height_max])))
    height_axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    height_axis.set_xticks(range(MAX_TRIALS + 1), ["Initial", *map(str, range(1, MAX_TRIALS + 1))])
    height_segments, height_colors = _height_segments(condition, series.trial_num)
    height_line = LineCollection(height_segments, colors=height_colors, linewidths=3.0, capstyle="butt", zorder=2)
    height_axis.add_collection(height_line)
    horizontal = height_segments[:, 0, 0] < height_segments[:, 1, 0]
    height_polygons = [
        [(x0, height_min), (x0, y0), (x1, y1), (x1, height_min)]
        for ((x0, y0), (x1, y1)) in height_segments[horizontal]
    ]
    height_fill_colors = 0.90 + 0.10 * to_rgba_array(np.asarray(height_colors)[horizontal])[:, :3]
    height_axis.add_collection(PolyCollection(
        height_polygons, facecolors=height_fill_colors, edgecolors="none", antialiaseds=False, zorder=0.5,
    ))
    adjusted_segments, adjusted_colors = _height_segments(condition, series.trial_num, include_adjustment=True)
    info_fields = (("Sitting Height", "User_Height_cm"), ("Shoulder Height", "Shoulder_Height_cm"),
                   ("Upper Arm Length", "Upper_Arm_cm"), ("Forearm Length", "Forearm_cm"))
    info = [f"{label}: {value:g}" for label, field in info_fields if np.isfinite(value := _number(row.get(field)))]
    if info:
        info_text = "Participant Dimensions (cm)\n" + "\n".join("   |   ".join(info[index:index + 2]) for index in range(0, len(info), 2))
        info_legend = height_axis.legend([], [], title=info_text, title_fontsize=14,
                                         loc="upper right", frameon=False,
                                         bbox_to_anchor=(0.99, 0.99))
        info_legend.get_title().set_multialignment("left")
        info_legend.get_title().set_color(TEXT_COLOR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
    if not writer.isOpened():
        plt.close(figure)
        raise RuntimeError(f"Could not open video writer: {output_path}")

    try:
        for cursor_time in cursor_times:
            past = segment_times <= cursor_time
            curve.set_color(np.where(past, state_colors, FUTURE_COLOR))
            revealed_fill = past[valid_fill]
            fill.set_verts(fill_polygons[revealed_fill])
            fill.set_facecolor(fill_colors[revealed_fill])
            cursor_x = angle_box.x0 + (cursor_time / duration) * angle_box.width
            cursor.set_xdata([cursor_x, cursor_x])
            revealed_strip = strip_segments.copy()
            revealed_strip[:, :, 0] = np.minimum(revealed_strip[:, :, 0], cursor_time)
            strip.set_segments(revealed_strip)

            if cursor_time >= duration:
                height_line.set_segments(adjusted_segments)
                height_line.set_color(adjusted_colors)

            figure.canvas.draw()
            frame_rgba = np.asarray(figure.canvas.buffer_rgba())
            writer.write(cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR))
    finally:
        writer.release()
        plt.close(figure)


def infer_raw_path(timeseries_path: Path) -> Path:
    suffix = "_shoulder_angle_timeseries_per_trial.csv"
    if not timeseries_path.name.endswith(suffix):
        raise ValueError("--raw-csv is required when the timeseries filename does not use the standard suffix.")
    return timeseries_path.with_name(timeseries_path.name.removesuffix(suffix) + "_experiment_raw_data_per_trial.csv")


def select_input_folder() -> Path | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        selected = filedialog.askdirectory(
            parent=root,
            title="그래프를 생성할 결과 CSV 폴더 선택",
            initialdir=str(Path(__file__).resolve().parent / "results"),
            mustexist=True,
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeseries_csv", type=Path, nargs="?", help="CSV file or results folder; omit to open a folder picker")
    parser.add_argument("--raw-csv", type=Path, help="Existing experiment_raw_data_per_trial CSV")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: graph_replay/participant_condition beside CSV)")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--hold-seconds", type=float, default=1.0, help="Show the post-trial height update at the end")
    args = parser.parse_args()

    source = args.timeseries_csv if args.timeseries_csv is not None else select_input_folder()
    if source is None:
        print("[GRAPH REPLAY] Folder selection cancelled.")
        return
    if not source.exists():
        parser.error(f"Input does not exist: {source}")
    csv_paths = sorted(source.rglob("*_shoulder_angle_timeseries_per_trial.csv")) if source.is_dir() else [source]
    if not csv_paths:
        parser.error(f"No shoulder_angle_timeseries_per_trial CSV files found in {source}")
    if args.raw_csv and len(csv_paths) > 1:
        parser.error("--raw-csv can only be used with a single timeseries CSV.")

    print(f"[GRAPH REPLAY] Found {len(csv_paths)} timeseries CSV file(s).")
    for timeseries_path in csv_paths:
        raw_path = args.raw_csv or infer_raw_path(timeseries_path)
        if not raw_path.is_file():
            print(f"[GRAPH REPLAY] Skipped; matching trial results CSV not found: {raw_path}")
            continue
        output_dir = args.output_dir or timeseries_path.parent / "graph_replay"
        if args.output_dir is None or len(csv_paths) > 1:
            output_dir /= raw_path.stem.removesuffix("_experiment_raw_data_per_trial")
        trials = load_trial_series(timeseries_path)
        condition = load_condition_data(raw_path)
        if not trials:
            print(f"[GRAPH REPLAY] Skipped; no shoulder samples: {timeseries_path}")
            continue

        for trial in trials:
            output_path = output_dir / f"trial_{trial.trial_num:02d}_graph.mp4"
            print(f"[GRAPH REPLAY] Trial {trial.trial_num}: {output_path}")
            render_trial_video(trial, condition, output_path, args.fps, args.hold_seconds)


if __name__ == "__main__":
    main()
