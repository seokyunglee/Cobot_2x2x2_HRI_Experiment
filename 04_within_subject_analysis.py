"""Run within-subject analyses from the finalized Stage 2 master dataset.

This script deliberately does not treat frame rows as independent samples.
Its input already contains one row per Participant x Condition x Trial.

This module assumes Stage 1 review and Stage 2 construction are already
complete. Continuous outcomes use successful, structurally valid trials. The
primary analysis is five-condition repeated-measures ANOVA with Bonferroni
paired comparisons, followed by a 2x2 repeated-measures ANOVA. Trial-level
regressions and nonparametric tests are retained as supplementary analyses.
"""

from __future__ import annotations

import itertools
import math
import re
import subprocess
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font
from scipy import linalg, stats


MASTER_DIR_NAME = "03_trial_level_master"
MASTER_FILENAME = "trial_level_master.csv"
OUTPUT_DIR_NAME = "04_within_subject_results"
OUTPUT_FILENAME = "within_subject_results.xlsx"
ORDER_FILENAME = "참가자 순서.txt"

OUTCOMES = {
    "Task_Time_Excluding_Observed_Speech_Wait_s": "Performance",
    "Work_Time_s": "Performance",
    "Rest_Time_s": "Performance",
    "Transition_Time_s": "Performance",
    "Rest_Ratio_of_WorkRest": "Performance",
    "Rest_Count": "Performance",
    "Work_Angle_Median_deg": "Posture",
    "Work_Angle_SD_deg": "Posture",
    "Work_Angle_P90_P10_deg": "Posture",
    "Work_Risk_Ratio": "Safety",
    "Target_Absolute_Error_deg": "Target induction",
    "Work_Frame_Target_MAE_deg": "Target induction",
}

OUTCOME_DISPLAY = {
    "Task_Time_Excluding_Observed_Speech_Wait_s": "Task time excluding speech wait (s)",
    "Work_Time_s": "Work time (s)",
    "Rest_Time_s": "Rest time (s)",
    "Transition_Time_s": "Transition time (s)",
    "Rest_Ratio_of_WorkRest": "Rest ratio of Work + Rest",
    "Rest_Count": "Rest count",
    "Work_Angle_Median_deg": "Work shoulder angle median (deg)",
    "Work_Angle_SD_deg": "Work shoulder angle SD (deg)",
    "Work_Angle_P90_P10_deg": "Work shoulder angle P90-P10 (deg)",
    "Work_Risk_Ratio": "Work risk-posture ratio",
    "Target_Absolute_Error_deg": "Target absolute error (deg)",
    "Work_Frame_Target_MAE_deg": "Work-frame target MAE (deg)",
}

CONDITION_HEADERS = {
    1: "Cond1 System-LLM",
    2: "Cond2 System-Rule",
    3: "Cond3 Worker-LLM",
    4: "Cond4 Worker-Rule",
    5: "Cond5 Control",
}

# The IRB plan and the collected files use different condition numbers.
# All calculations use CURRENT condition numbers; the plan number is retained
# only as a reporting crosswalk.
IRB_PLAN_CONDITION_NUMBERS = {
    1: 5,  # System-LLM
    2: 4,  # System-Rule
    3: 3,  # Worker-LLM
    4: 2,  # Worker-Rule
    5: 1,  # Control
}


def choose_root_folder() -> Path | None:
    script = r"""
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Select the HRI root folder containing 03_trial_level_master'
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


def effect_size_magnitude(value: float, small: float, medium: float, large: float) -> str:
    if not math.isfinite(value):
        return "Unavailable"
    absolute = abs(value)
    if absolute >= large:
        return "Large"
    if absolute >= medium:
        return "Medium"
    if absolute >= small:
        return "Small"
    return "Below small threshold"


def effect_code(values: np.ndarray, levels: list[int]) -> tuple[np.ndarray, list[str]]:
    """Sum-to-zero coding; the final level is represented by -1 in all columns."""
    matrix = np.zeros((len(values), len(levels) - 1), dtype=float)
    for column, level in enumerate(levels[:-1]):
        matrix[values == level, column] = 1.0
    matrix[values == levels[-1], :] = -1.0
    return matrix, [f"level_{level}" for level in levels[:-1]]


def participant_fixed_effects(participants: np.ndarray) -> tuple[np.ndarray, list[str]]:
    levels = sorted(pd.Series(participants).astype(str).unique())
    if len(levels) <= 1:
        return np.empty((len(participants), 0)), []
    matrix = np.column_stack([(participants == level).astype(float) for level in levels[1:]])
    return matrix, [f"Participant[{level}]" for level in levels[1:]]


def clustered_ols(
    y: np.ndarray,
    x: np.ndarray,
    clusters: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    beta = np.linalg.pinv(x) @ y
    residual = y - x @ beta
    rank = int(np.linalg.matrix_rank(x))
    unique_clusters = np.unique(clusters)
    cluster_count = len(unique_clusters)
    bread = np.linalg.pinv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for cluster in unique_clusters:
        take = clusters == cluster
        score = x[take].T @ residual[take]
        meat += np.outer(score, score)
    covariance = bread @ meat @ bread
    if cluster_count > 1 and len(y) > rank:
        covariance *= (cluster_count / (cluster_count - 1)) * ((len(y) - 1) / (len(y) - rank))
    return beta, covariance, len(y), cluster_count, rank


def wald_test(
    beta: np.ndarray,
    covariance: np.ndarray,
    indices: list[int],
    cluster_count: int,
) -> tuple[float, int, int, float]:
    estimate = beta[indices]
    sub_covariance = covariance[np.ix_(indices, indices)]
    numerator_df = max(1, int(np.linalg.matrix_rank(sub_covariance)))
    statistic = float(estimate.T @ np.linalg.pinv(sub_covariance) @ estimate / numerator_df)
    denominator_df = max(1, cluster_count - 1)
    p_value = float(stats.f.sf(statistic, numerator_df, denominator_df))
    return statistic, numerator_df, denominator_df, p_value


def prepare_outcome(master: pd.DataFrame, outcome: str, conditions: list[int]) -> pd.DataFrame:
    data = master.copy()
    data["Condition_Num"] = pd.to_numeric(data["Condition_Num"], errors="coerce")
    data["Trial_Num"] = pd.to_numeric(data["Trial_Num"], errors="coerce")
    data[outcome] = pd.to_numeric(data[outcome], errors="coerce")
    structure_ok = data["Label_Structure_OK"].map(as_bool)
    completed = data["Trial_Completed"].map(as_bool)
    keep = (
        structure_ok
        & completed
        & data["Condition_Num"].isin(conditions)
        & data["Trial_Num"].between(1, 5)
        & np.isfinite(data[outcome])
    )
    return data.loc[keep].copy()


def complete_condition_matrix(
    data: pd.DataFrame, outcome: str, conditions: list[int] | None = None,
) -> pd.DataFrame:
    """Mean of eligible trials, complete across the conditions required by this model."""
    conditions = [1, 2, 3, 4, 5] if conditions is None else conditions
    matrix = (
        data.groupby(["Participant_ID", "Condition_Num"], observed=True)[outcome]
        .mean()
        .unstack()
        .reindex(columns=conditions)
        .dropna(how="any")
    )
    matrix.columns = [int(column) for column in matrix.columns]
    return matrix


def mauchly_sphericity(values: np.ndarray) -> tuple[float, float, int, float, float]:
    """Return Mauchly W, chi-square, df, p, and Greenhouse-Geisser epsilon."""
    participant_count, condition_count = values.shape
    contrast_dimension = condition_count - 1
    # Project out participant intercepts before covariance calculation. This also
    # avoids the artificial zero eigenvalue of a double-centered k by k matrix.
    scores = values @ linalg.helmert(condition_count).T
    eigenvalues = np.linalg.eigvalsh(np.atleast_2d(np.cov(scores, rowvar=False, ddof=1)))
    eigenvalues = np.maximum(eigenvalues, 0.0)
    df = int(contrast_dimension * (contrast_dimension + 1) / 2 - 1)
    if float(np.max(eigenvalues)) == 0:
        return math.nan, math.nan, df, math.nan, math.nan

    eigenvalue_sum = float(np.sum(eigenvalues))
    eigenvalue_square_sum = float(np.sum(eigenvalues**2))
    epsilon_gg = (
        eigenvalue_sum**2 / (contrast_dimension * eigenvalue_square_sum)
        if eigenvalue_square_sum > 0
        else math.nan
    )
    epsilon_gg = float(np.clip(epsilon_gg, 1 / contrast_dimension, 1.0))
    if np.min(eigenvalues) <= np.max(eigenvalues) * 1e-12:
        return 0.0, math.inf, df, 0.0, epsilon_gg
    mean_eigenvalue = eigenvalue_sum / contrast_dimension
    w = float(np.exp(np.log(eigenvalues).sum() - contrast_dimension * math.log(mean_eigenvalue)))
    w = float(np.clip(w, np.finfo(float).tiny, 1.0))
    correction = 1 - (
        (2 * contrast_dimension**2 + contrast_dimension + 2)
        / (6 * contrast_dimension * (participant_count - 1))
    )
    chi_square = float(-(participant_count - 1) * correction * math.log(w))
    p_value = float(stats.chi2.sf(chi_square, df))
    return w, chi_square, df, p_value, epsilon_gg


def repeated_measures_analysis(
    data: pd.DataFrame,
    outcome: str,
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    """Plan-aligned one-way RM-ANOVA, Friedman test, and all 10 post-hoc pairs."""
    matrix = complete_condition_matrix(data, outcome)
    participant_count, condition_count = matrix.shape
    if participant_count < 5 or condition_count != 5:
        return None, []

    values = matrix.to_numpy(float)
    grand_mean = float(np.mean(values))
    participant_means = np.mean(values, axis=1)
    condition_means = np.mean(values, axis=0)
    ss_total = float(np.sum((values - grand_mean) ** 2))
    ss_participant = float(condition_count * np.sum((participant_means - grand_mean) ** 2))
    ss_condition = float(participant_count * np.sum((condition_means - grand_mean) ** 2))
    residuals = values - participant_means[:, None] - condition_means[None, :] + grand_mean
    ss_error = float(np.sum(residuals**2))
    df_condition = condition_count - 1
    df_error = (participant_count - 1) * df_condition
    ms_condition = ss_condition / df_condition
    ms_error = ss_error / df_error if df_error > 0 else math.nan
    f_value = ms_condition / ms_error if ms_error > 0 else (math.inf if ms_condition > 0 else math.nan)
    p_uncorrected = float(stats.f.sf(f_value, df_condition, df_error))
    partial_eta_squared = (
        ss_condition / (ss_condition + ss_error)
        if ss_condition + ss_error > 0
        else math.nan
    )

    residual_vector = residuals.ravel()
    shapiro_p = (
        float(stats.shapiro(residual_vector).pvalue)
        if len(residual_vector) >= 3 and float(np.std(residual_vector)) > 0
        else math.nan
    )
    mauchly_w, mauchly_chi, mauchly_df, mauchly_p, epsilon_gg = mauchly_sphericity(values)
    gg_df_condition = df_condition * epsilon_gg if math.isfinite(epsilon_gg) else math.nan
    gg_df_error = df_error * epsilon_gg if math.isfinite(epsilon_gg) else math.nan
    gg_p = (
        float(stats.f.sf(f_value, gg_df_condition, gg_df_error))
        if math.isfinite(gg_df_condition) and math.isfinite(gg_df_error)
        else math.nan
    )
    use_gg = bool(math.isfinite(mauchly_p) and mauchly_p < 0.05)
    selected_p = gg_p if use_gg else p_uncorrected
    selected_source = "Greenhouse-Geisser corrected" if use_gg else "Uncorrected RM-ANOVA"

    friedman = stats.friedmanchisquare(*(values[:, index] for index in range(condition_count)))
    friedman_chi = float(friedman.statistic)
    friedman_p = float(friedman.pvalue)
    kendalls_w = friedman_chi / (participant_count * (condition_count - 1))
    # Analysis family is fixed before interpreting results. Normality diagnostics
    # never choose whichever test is significant. Friedman remains sensitivity.
    plan_primary_test = selected_source
    plan_primary_p = selected_p
    plan_effect_size = partial_eta_squared
    plan_effect_size_name = "Partial eta squared"

    posthoc_rows: list[dict[str, object]] = []
    pair_count = math.comb(condition_count, 2)
    bonferroni_alpha = 0.05 / pair_count
    critical = float(stats.t.ppf(1 - bonferroni_alpha / 2, participant_count - 1))
    for condition_a, condition_b in itertools.combinations(range(1, condition_count + 1), 2):
        difference = matrix[condition_a].to_numpy(float) - matrix[condition_b].to_numpy(float)
        mean_difference = float(np.mean(difference))
        sd_difference = float(np.std(difference, ddof=1))
        se_difference = sd_difference / math.sqrt(participant_count) if sd_difference > 0 else 0.0
        t_result = stats.ttest_1samp(difference, popmean=0.0, nan_policy="omit")
        nonzero = difference[np.abs(difference) > 1e-12]
        if len(nonzero):
            wilcoxon_p = float(stats.wilcoxon(nonzero).pvalue)
            ranks = stats.rankdata(np.abs(nonzero))
            positive_rank = float(np.sum(ranks[nonzero > 0]))
            negative_rank = float(np.sum(ranks[nonzero < 0]))
            rank_biserial = (positive_rank - negative_rank) / (positive_rank + negative_rank)
        else:
            wilcoxon_p = 1.0
            rank_biserial = 0.0
        difference_shapiro_p = (
            float(stats.shapiro(difference).pvalue)
            if participant_count >= 3 and sd_difference > 0
            else math.nan
        )
        t_p = float(t_result.pvalue)
        t_p_bonferroni = min(1.0, pair_count * t_p) if math.isfinite(t_p) else math.nan
        wilcoxon_p_bonferroni = min(1.0, pair_count * wilcoxon_p)
        plan_posthoc_method = "Paired t-test + Bonferroni"
        plan_posthoc_p = t_p_bonferroni
        plan_posthoc_effect = mean_difference / sd_difference if sd_difference > 0 else math.nan
        plan_posthoc_effect_name = "Cohen's dz"
        plan_posthoc_effect_magnitude = effect_size_magnitude(
            plan_posthoc_effect,
            0.20, 0.50, 0.80,
        )
        posthoc_rows.append(
            {
                "Outcome": outcome,
                "Outcome_Group": OUTCOMES[outcome],
                "Condition_A": CONDITION_HEADERS[condition_a],
                "Condition_B": CONDITION_HEADERS[condition_b],
                "Contrast": f"Cond{condition_a} - Cond{condition_b}",
                "N_Complete_Participants": participant_count,
                "Mean_A": float(matrix[condition_a].mean()),
                "Mean_B": float(matrix[condition_b].mean()),
                "Mean_Paired_Difference_A_minus_B": mean_difference,
                "Bonferroni_CI_Low": mean_difference - critical * se_difference,
                "Bonferroni_CI_High": mean_difference + critical * se_difference,
                "Cohen_dz": mean_difference / sd_difference if sd_difference > 0 else math.nan,
                "Difference_Shapiro_p": difference_shapiro_p,
                "Paired_t": float(t_result.statistic),
                "Paired_t_p": t_p,
                "Paired_t_p_Bonferroni_10": t_p_bonferroni,
                "Wilcoxon_p": wilcoxon_p,
                "Wilcoxon_p_Bonferroni_10": wilcoxon_p_bonferroni,
                "Rank_Biserial": rank_biserial,
                "Plan_Posthoc_Method": plan_posthoc_method,
                "Plan_Posthoc_p_Bonferroni": plan_posthoc_p,
                "Plan_Posthoc_Effect_Size": plan_posthoc_effect,
                "Plan_Posthoc_Effect_Size_Name": plan_posthoc_effect_name,
                "Plan_Posthoc_Effect_Magnitude": plan_posthoc_effect_magnitude,
                "Plan_Primary_Posthoc_Eligible": plan_primary_p < 0.05,
                "RM_ANOVA_Posthoc_Eligible": selected_p < 0.05,
                "Friedman_Posthoc_Eligible": friedman_p < 0.05,
                "Direction_Not_Quality": (
                    f"{CONDITION_HEADERS[condition_a]} higher"
                    if mean_difference > 0
                    else f"{CONDITION_HEADERS[condition_b]} higher"
                    if mean_difference < 0
                    else "Equal means"
                ),
            }
        )

    finite_difference_shapiro = [
        row["Difference_Shapiro_p"]
        for row in posthoc_rows
        if math.isfinite(row["Difference_Shapiro_p"])
    ]
    minimum_difference_shapiro = min(finite_difference_shapiro, default=math.nan)
    nonnormal_difference_count = sum(
        row["Difference_Shapiro_p"] < 0.05
        for row in posthoc_rows
        if math.isfinite(row["Difference_Shapiro_p"])
    )
    omnibus_row = {
        "Outcome": outcome,
        "Outcome_Group": OUTCOMES[outcome],
        "N_Complete_Participants": participant_count,
        "Aggregation": "Mean of eligible successful trials within Participant x Condition",
        "RM_ANOVA_F": f_value,
        "RM_ANOVA_df1": df_condition,
        "RM_ANOVA_df2": df_error,
        "RM_ANOVA_p_Uncorrected": p_uncorrected,
        "Partial_Eta_Squared": partial_eta_squared,
        "Mauchly_W": mauchly_w,
        "Mauchly_Chi_Square": mauchly_chi,
        "Mauchly_df": mauchly_df,
        "Mauchly_p": mauchly_p,
        "Sphericity_Violated_p_lt_0_05": use_gg,
        "Greenhouse_Geisser_Epsilon": epsilon_gg,
        "GG_df1": gg_df_condition,
        "GG_df2": gg_df_error,
        "RM_ANOVA_p_GG": gg_p,
        "RM_ANOVA_Selected_p": selected_p,
        "RM_ANOVA_Selected_p_Source": selected_source,
        "Reported_df1": gg_df_condition if use_gg else df_condition,
        "Reported_df2": gg_df_error if use_gg else df_error,
        "SS_Condition": ss_condition,
        "SS_Participant": ss_participant,
        "SS_Error": ss_error,
        "SS_Total": ss_total,
        "Residual_Shapiro_p": shapiro_p,
        "Residual_Normality_Warning_p_lt_0_05": bool(math.isfinite(shapiro_p) and shapiro_p < 0.05),
        "Minimum_Pair_Difference_Shapiro_p": minimum_difference_shapiro,
        "N_of_10_Nonnormal_Pair_Differences": nonnormal_difference_count,
        "Friedman_Chi_Square": friedman_chi,
        "Friedman_df": condition_count - 1,
        "Friedman_p": friedman_p,
        "Kendalls_W": kendalls_w,
        "Plan_Primary_Test": plan_primary_test,
        "Plan_Primary_p": plan_primary_p,
        "Plan_Primary_Effect_Size": plan_effect_size,
        "Plan_Primary_Effect_Size_Name": plan_effect_size_name,
        "Plan_Primary_Effect_Magnitude": effect_size_magnitude(
            plan_effect_size,
            0.01, 0.06, 0.14,
        ),
        "Interpretation_Route": "RM-ANOVA primary; paired t-Bonferroni posthoc; Friedman/Wilcoxon sensitivity only",
        "Normality_Diagnostic_Note": "Pooled residuals are dependent; pooled Shapiro is descriptive only. Inspect per-participant contrasts in NORMALITY_DIAGNOSTICS.",
    }
    return omnibus_row, posthoc_rows


def normalize_participant_id(value: object) -> str:
    match = re.search(r"\d+", str(value))
    return str(int(match.group())) if match else str(value).strip()


def contrast_summary(values: np.ndarray) -> dict[str, float]:
    """One observation per participant; for a 1-df within effect F equals t squared."""
    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    se = sd / math.sqrt(n)
    t = mean / se if se > 0 else (math.copysign(math.inf, mean) if mean else math.nan)
    p = float(2 * stats.t.sf(abs(t), n - 1))
    f = t**2
    eta = f / (f + n - 1) if math.isfinite(f) else (1.0 if math.isinf(f) else math.nan)
    critical = float(stats.t.ppf(.975, n - 1))
    return {"Estimate": mean, "SE": se, "CI95_Low": mean - critical * se,
            "CI95_High": mean + critical * se, "t": t, "F": f,
            "df1": 1, "df2": n - 1, "p_value": p,
            "Partial_Eta_Squared": eta,
            "Cohen_dz": mean / sd if sd > 0 else math.nan,
            "Contrast_Shapiro_p": float(stats.shapiro(values).pvalue) if sd > 0 else math.nan}


def factorial_rm_anova(data: pd.DataFrame, outcome: str) -> tuple[list[dict], list[dict]]:
    """Balanced 2x2 fully within-subject ANOVA; each effect has its own subject error.

    With two levels per factor every effect has 1 df. Testing each participant's
    marginal contrast against zero is algebraically identical to the RM-ANOVA
    F test, including the interaction (difference of differences).
    """
    wide = complete_condition_matrix(data, outcome, [1, 2, 3, 4])
    n = len(wide)
    if n < 5:
        return [], []
    c1, c2, c3, c4 = (wide[c].to_numpy(float) for c in [1, 2, 3, 4])
    contrasts = [
        ("Leadership: System - Worker", (c1+c2-c3-c4)/2),
        ("Adjustment: LLM - Rule", (c1+c3-c2-c4)/2),
        ("Leadership x Adjustment", (c1-c2)-(c3-c4)),
    ]
    rows = [{"Outcome": outcome, "Term": name, "N_Participants": n,
             **contrast_summary(values), "Model": "2x2 repeated-measures ANOVA",
             "Sphericity": "Automatic: all effects have one numerator df"}
            for name, values in contrasts]
    interaction_p = rows[2]["p_value"]
    simple = []
    # A single family of four follow-ups, inspected if the interaction is significant.
    for name, values in [
        ("LLM - Rule within System (C1-C2)", c1-c2),
        ("LLM - Rule within Worker (C3-C4)", c3-c4),
        ("System - Worker within LLM (C1-C3)", c1-c3),
        ("System - Worker within Rule (C2-C4)", c2-c4),
    ]:
        result = contrast_summary(values)
        critical = float(stats.t.ppf(1-.05/(2*4), n-1))
        p = result["p_value"]
        simple.append({"Outcome": outcome, "Contrast": name, "N_Participants": n,
                       **result, "p_Bonferroni_4": min(1.0, 4*p) if math.isfinite(p) else math.nan,
                       "Bonferroni_CI_Low": result["Estimate"]-critical*result["SE"],
                       "Bonferroni_CI_High": result["Estimate"]+critical*result["SE"],
                       "Interaction_p": interaction_p,
                       "Interaction_Followup_Eligible": interaction_p < .05})
    return rows, simple


def normality_diagnostics(data: pd.DataFrame, outcome: str) -> list[dict]:
    """Each diagnostic vector uses one score per participant, not pooled residuals."""
    wide = complete_condition_matrix(data, outcome)
    if len(wide) < 5:
        return []
    vectors = [(f"Condition {c} means", wide[c].to_numpy(float)) for c in wide]
    for count in range(1, 5):
        # Helmert contrast: average of first j conditions minus condition j+1.
        vectors.append((f"Helmert: mean(C1..C{count}) - C{count+1}",
                        wide.iloc[:, :count].mean(axis=1).to_numpy()-wide.iloc[:, count].to_numpy()))
    rows = []
    for label, values in vectors:
        p = float(stats.shapiro(values).pvalue) if np.std(values) > 0 else math.nan
        q1, q3 = np.quantile(values, [.25, .75])
        rows.append({"Outcome": outcome, "Diagnostic": label, "N_Participants": len(values),
                     "Shapiro_p": p, "Skewness": float(stats.skew(values, bias=False)) if np.std(values)>0 else math.nan,
                     "N_Outside_3_IQR": int(np.sum((values<q1-3*(q3-q1)) | (values>q3+3*(q3-q1)))),
                     "Use": "Distribution diagnostic only; does not automatically select the analysis"})
    return rows


def load_condition_order(
    root: Path,
    master: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the manually supplied counterbalanced sequence using current data numbering."""
    order_path = root / ORDER_FILENAME
    check_rows: list[dict[str, object]] = []
    if not order_path.exists():
        check_rows.append({"Check": "Order file", "Value": f"Not found: {order_path}"})
        return pd.DataFrame(), pd.DataFrame(check_rows)

    text = order_path.read_text(encoding="utf-8-sig")
    rows: list[dict[str, object]] = []
    invalid_lines: list[str] = []
    for line in text.splitlines():
        match = re.search(r"참가자\s*(\d+)\s*:\s*(.*)", line)
        if not match:
            continue
        participant = str(int(match.group(1)))
        sequence = [int(value) for value in re.findall(r"[1-5]", match.group(2))]
        if len(sequence) != 5 or set(sequence) != {1, 2, 3, 4, 5}:
            invalid_lines.append(line.strip())
            continue
        sequence_label = "-".join(map(str, sequence))
        for period, condition in enumerate(sequence, start=1):
            rows.append(
                {
                    "Participant_ID": participant,
                    "Condition_Num": condition,
                    "Condition_Period": period,
                    "Sequence": sequence_label,
                }
            )

    order = pd.DataFrame(rows)
    master_participants = {
        normalize_participant_id(value) for value in master["Participant_ID"].dropna().unique()
    }
    order_participants = set(order["Participant_ID"].unique()) if not order.empty else set()
    check_rows.extend(
        [
            {"Check": "Order file path", "Value": str(order_path)},
            {"Check": "Participants in order file", "Value": len(order_participants)},
            {"Check": "Participants in current master", "Value": len(master_participants)},
            {
                "Check": "Order participants absent from master",
                "Value": ", ".join(sorted(order_participants - master_participants, key=int)) or "None",
            },
            {
                "Check": "Master participants absent from order file",
                "Value": ", ".join(sorted(master_participants - order_participants, key=int)) or "None",
            },
            {"Check": "Invalid sequence lines", "Value": " | ".join(invalid_lines) or "None"},
            {
                "Check": "Numbering used for merge",
                "Value": "Current data numbering: C1 System-LLM, C2 System-Rule, C3 Worker-LLM, C4 Worker-Rule, C5 Control",
            },
        ]
    )
    if not order.empty:
        sequence_counts = order.drop_duplicates("Participant_ID")["Sequence"].value_counts().sort_index()
        for sequence, count in sequence_counts.items():
            check_rows.append({"Check": f"Sequence count {sequence}", "Value": int(count)})
        analysis_order = order[order["Participant_ID"].isin(master_participants)]
        balance = pd.crosstab(analysis_order["Condition_Period"], analysis_order["Condition_Num"])
        for period in balance.index:
            check_rows.append(
                {
                    "Check": f"Analyzed participants at period {period}",
                    "Value": ", ".join(
                        f"C{condition}={int(balance.at[period, condition])}"
                        for condition in balance.columns
                    ),
                }
            )
    return order, pd.DataFrame(check_rows)


def period_sensitivity_model(
    data: pd.DataFrame,
    outcome: str,
    order: pd.DataFrame,
) -> list[dict[str, object]]:
    """Participant-condition mean model adjusted for actual experimental period."""
    if order.empty:
        return []
    means = (
        data.groupby(["Participant_ID", "Condition_Num"], observed=True)[outcome]
        .mean()
        .reset_index()
    )
    means["Participant_ID"] = means["Participant_ID"].map(normalize_participant_id)
    merged = means.merge(order, on=["Participant_ID", "Condition_Num"], how="inner")
    complete_participants = (
        merged.groupby("Participant_ID", observed=True)["Condition_Num"].nunique()
    )
    complete_participants = complete_participants[complete_participants == 5].index
    merged = merged[merged["Participant_ID"].isin(complete_participants)].copy()
    if len(merged) < 40 or merged["Participant_ID"].nunique() < 8:
        return []

    participants = merged["Participant_ID"].astype(str).to_numpy()
    participant_matrix, _ = participant_fixed_effects(participants)
    condition_matrix, _ = effect_code(merged["Condition_Num"].astype(int).to_numpy(), [1, 2, 3, 4, 5])
    period_matrix, _ = effect_code(merged["Condition_Period"].astype(int).to_numpy(), [1, 2, 3, 4, 5])
    x = np.column_stack([np.ones(len(merged)), participant_matrix, condition_matrix, period_matrix])
    participant_end = 1 + participant_matrix.shape[1]
    condition_indices = list(range(participant_end, participant_end + 4))
    period_indices = list(range(participant_end + 4, participant_end + 8))
    beta, covariance, n, clusters, _ = clustered_ols(
        merged[outcome].to_numpy(float), x, participants
    )
    rows: list[dict[str, object]] = []
    for term, indices in (
        ("Condition adjusted for actual period", condition_indices),
        ("Actual condition period (1st-5th)", period_indices),
    ):
        f_value, df_num, df_den, p_value = wald_test(beta, covariance, indices, clusters)
        rows.append(
            {
                "Outcome": outcome,
                "Outcome_Group": OUTCOMES[outcome],
                "Model": "Participant fixed effects + Condition + actual Period",
                "Term": term,
                "N_Participant_Condition_Rows": n,
                "N_Complete_Participants": clusters,
                "F": f_value,
                "df_num": df_num,
                "df_den": df_den,
                "p_value": p_value,
            }
        )
    return rows


def condition_trial_model(data: pd.DataFrame, outcome: str) -> list[dict[str, object]]:
    levels = [1, 2, 3, 4, 5]
    if len(data) < 50 or data["Participant_ID"].nunique() < 8:
        return []
    condition_values = data["Condition_Num"].astype(int).to_numpy()
    if not set(levels).issubset(set(condition_values)):
        return []
    participants = data["Participant_ID"].astype(str).to_numpy()
    participant_matrix, _ = participant_fixed_effects(participants)
    condition_matrix, _ = effect_code(condition_values, levels)
    trial_centered = data["Trial_Num"].to_numpy(float) - 3.0
    interactions = condition_matrix * trial_centered[:, None]
    x = np.column_stack(
        [np.ones(len(data)), participant_matrix, condition_matrix, trial_centered, interactions]
    )
    participant_end = 1 + participant_matrix.shape[1]
    condition_indices = list(range(participant_end, participant_end + condition_matrix.shape[1]))
    trial_index = participant_end + condition_matrix.shape[1]
    interaction_indices = list(range(trial_index + 1, x.shape[1]))
    beta, covariance, n, clusters, _ = clustered_ols(
        data[outcome].to_numpy(float), x, participants
    )
    rows: list[dict[str, object]] = []
    for term, indices in (
        ("Condition (at mean Trial)", condition_indices),
        ("Linear Trial trend (average)", [trial_index]),
        ("Condition x Linear Trial", interaction_indices),
    ):
        f_value, df_num, df_den, p_value = wald_test(beta, covariance, indices, clusters)
        rows.append(
            {
                "Outcome": outcome,
                "Outcome_Group": OUTCOMES[outcome],
                "Model": "5-condition participant fixed effects",
                "Term": term,
                "N_Trial_Rows": n,
                "N_Participants": clusters,
                "F": f_value,
                "df_num": df_num,
                "df_den": df_den,
                "p_value": p_value,
            }
        )
    return rows


def factorial_model(data: pd.DataFrame, outcome: str) -> list[dict[str, object]]:
    data = data[data["Condition_Num"].isin([1, 2, 3, 4])].copy()
    if len(data) < 40 or data["Participant_ID"].nunique() < 8:
        return []
    participants = data["Participant_ID"].astype(str).to_numpy()
    participant_matrix, _ = participant_fixed_effects(participants)
    condition = data["Condition_Num"].astype(int).to_numpy()
    leadership = np.where(np.isin(condition, [1, 2]), 0.5, -0.5)
    adjustment = np.where(np.isin(condition, [1, 3]), 0.5, -0.5)
    trial = data["Trial_Num"].to_numpy(float) - 3.0
    effects = np.column_stack(
        [
            leadership,
            adjustment,
            leadership * adjustment,
            trial,
            leadership * trial,
            adjustment * trial,
            leadership * adjustment * trial,
        ]
    )
    effect_names = [
        "Leadership: System - Worker",
        "Adjustment: LLM - Rule",
        "Leadership x Adjustment",
        "Linear Trial trend",
        "Leadership x Trial",
        "Adjustment x Trial",
        "Leadership x Adjustment x Trial",
    ]
    x = np.column_stack([np.ones(len(data)), participant_matrix, effects])
    first_effect = 1 + participant_matrix.shape[1]
    beta, covariance, n, clusters, _ = clustered_ols(
        data[outcome].to_numpy(float), x, participants
    )
    rows: list[dict[str, object]] = []
    critical = float(stats.t.ppf(0.975, max(1, clusters - 1)))
    for offset, term in enumerate(effect_names):
        index = first_effect + offset
        estimate = float(beta[index])
        standard_error = math.sqrt(max(0.0, float(covariance[index, index])))
        t_value = estimate / standard_error if standard_error > 0 else math.nan
        p_value = (
            float(2 * stats.t.sf(abs(t_value), clusters - 1))
            if math.isfinite(t_value) and clusters > 1
            else math.nan
        )
        rows.append(
            {
                "Outcome": outcome,
                "Outcome_Group": OUTCOMES[outcome],
                "Term": term,
                "N_Trial_Rows": n,
                "N_Participants": clusters,
                "Estimate": estimate,
                "Cluster_SE": standard_error,
                "CI95_Low": estimate - critical * standard_error,
                "CI95_High": estimate + critical * standard_error,
                "t": t_value,
                "df": max(1, clusters - 1),
                "p_value": p_value,
            }
        )
    return rows


def holm_adjust(p_values: list[float]) -> list[float]:
    result = [math.nan] * len(p_values)
    finite = [(index, value) for index, value in enumerate(p_values) if math.isfinite(value)]
    finite.sort(key=lambda pair: pair[1])
    running = 0.0
    count = len(finite)
    for rank, (index, value) in enumerate(finite):
        adjusted = min(1.0, (count - rank) * value)
        running = max(running, adjusted)
        result[index] = running
    return result


def paired_test_rows(
    participant_means: pd.DataFrame,
    outcome: str,
    contrasts: list[tuple[str, np.ndarray]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, difference in contrasts:
        difference = difference[np.isfinite(difference)]
        n = len(difference)
        if n < 5:
            continue
        mean = float(np.mean(difference))
        sd = float(np.std(difference, ddof=1)) if n > 1 else math.nan
        t_result = stats.ttest_1samp(difference, popmean=0.0, nan_policy="omit")
        nonzero = difference[np.abs(difference) > 1e-12]
        if len(nonzero):
            try:
                wilcoxon_p = float(stats.wilcoxon(nonzero).pvalue)
            except ValueError:
                wilcoxon_p = math.nan
        else:
            wilcoxon_p = 1.0
        rows.append(
            {
                "Outcome": outcome,
                "Outcome_Group": OUTCOMES[outcome],
                "Contrast": name,
                "N_Participants": n,
                "Mean_Paired_Difference": mean,
                "SD_Paired_Difference": sd,
                "Cohen_dz": mean / sd if math.isfinite(sd) and sd > 0 else math.nan,
                "t": float(t_result.statistic),
                "t_p_value": float(t_result.pvalue),
                "Wilcoxon_p_value": wilcoxon_p,
            }
        )
    return rows


def participant_contrasts(data: pd.DataFrame, outcome: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    means = data.groupby(["Participant_ID", "Condition_Num"], observed=True)[outcome].mean().unstack()
    control_rows: list[dict[str, object]] = []
    if 5 in means.columns:
        contrasts = []
        for condition in [1, 2, 3, 4]:
            if condition in means.columns:
                take = means[[condition, 5]].dropna()
                contrasts.append((f"Cond{condition} - Control", (take[condition] - take[5]).to_numpy(float)))
        control_rows = paired_test_rows(means, outcome, contrasts)
        t_adjusted = holm_adjust([row["t_p_value"] for row in control_rows])
        w_adjusted = holm_adjust([row["Wilcoxon_p_value"] for row in control_rows])
        for row, t_p, w_p in zip(control_rows, t_adjusted, w_adjusted):
            row["t_p_Holm"] = t_p
            row["Wilcoxon_p_Holm"] = w_p

    factorial_rows: list[dict[str, object]] = []
    complete = means.dropna(subset=[column for column in [1, 2, 3, 4] if column in means.columns])
    if all(column in complete.columns for column in [1, 2, 3, 4]) and len(complete):
        contrasts = [
            ("Leadership: System - Worker", ((complete[1] + complete[2]) / 2 - (complete[3] + complete[4]) / 2).to_numpy(float)),
            ("Adjustment: LLM - Rule", ((complete[1] + complete[3]) / 2 - (complete[2] + complete[4]) / 2).to_numpy(float)),
            ("Leadership x Adjustment", ((complete[1] - complete[2]) - (complete[3] - complete[4])).to_numpy(float)),
        ]
        factorial_rows = paired_test_rows(complete, outcome, contrasts)
    return control_rows, factorial_rows


def descriptive_rows(master: pd.DataFrame, outcome: str) -> list[dict[str, object]]:
    data = prepare_outcome(master, outcome, [1, 2, 3, 4, 5])
    rows: list[dict[str, object]] = []
    for (condition, trial), group in data.groupby(["Condition_Num", "Trial_Num"], observed=True):
        values = group[outcome].dropna().to_numpy(float)
        rows.append(
            {
                "Outcome": outcome,
                "Outcome_Group": OUTCOMES[outcome],
                "Condition_Num": int(condition),
                "Trial_Num": int(trial),
                "N_Trial_Rows": len(values),
                "N_Participants": group["Participant_ID"].nunique(),
                "Mean": float(np.mean(values)) if len(values) else math.nan,
                "SD": float(np.std(values, ddof=1)) if len(values) > 1 else math.nan,
                "Median": float(np.median(values)) if len(values) else math.nan,
                "Q1": float(np.quantile(values, 0.25)) if len(values) else math.nan,
                "Q3": float(np.quantile(values, 0.75)) if len(values) else math.nan,
            }
        )
    return rows


def completion_summary(master: pd.DataFrame) -> pd.DataFrame:
    data = master.copy()
    data["Trial_Completed_bool"] = data["Trial_Completed"].map(as_bool)
    data["Is_Abandoned_bool"] = data["Is_Abandoned"].map(as_bool)
    rows: list[dict[str, object]] = []
    for condition, group in data.groupby("Condition_Num", observed=True):
        rows.append(
            {
                "Condition_Num": int(condition),
                "Trial_Rows": len(group),
                "Participants": group["Participant_ID"].nunique(),
                "Completed": int(group["Trial_Completed_bool"].sum()),
                "Completion_Rate": float(group["Trial_Completed_bool"].mean()),
                "Abandoned": int(group["Is_Abandoned_bool"].sum()),
            }
        )
    return pd.DataFrame(rows)


def target_trajectory_summary(master: pd.DataFrame) -> pd.DataFrame:
    """Show that Trial_Num follows different target trajectories across conditions."""
    target_column = "Target_Angle_Median_deg"
    if target_column not in master.columns:
        return pd.DataFrame()
    data = prepare_outcome(master, target_column, [1, 2, 3, 4, 5])
    rows: list[dict[str, object]] = []
    for (condition, trial), group in data.groupby(["Condition_Num", "Trial_Num"], observed=True):
        values = group[target_column].dropna().to_numpy(float)
        rows.append(
            {
                "Condition_Num": int(condition),
                "Condition": CONDITION_HEADERS[int(condition)],
                "Trial_Num": int(trial),
                "N_Successful_Trials": len(values),
                "Target_Angle_Mean_deg": float(np.mean(values)) if len(values) else math.nan,
                "Target_Angle_Median_deg": float(np.median(values)) if len(values) else math.nan,
                "Interpretation_Warning": "Trial trend includes the condition-specific target-adjustment trajectory; it is not a pure learning/fatigue effect.",
            }
        )
    return pd.DataFrame(rows)


def readable_main_results(condition_tests: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    term_columns = {
        "Condition (at mean Trial)": "Condition",
        "Linear Trial trend (average)": "Trial_Trend",
        "Condition x Linear Trial": "Condition_x_Trial",
    }
    for (outcome, outcome_group), group in condition_tests.groupby(
        ["Outcome", "Outcome_Group"], observed=True
    ):
        row: dict[str, object] = {"Outcome": outcome, "Outcome_Group": outcome_group}
        for term, prefix in term_columns.items():
            match = group[group["Term"] == term]
            row[f"{prefix}_F"] = float(match["F"].iloc[0]) if not match.empty else math.nan
            row[f"{prefix}_p"] = float(match["p_value"].iloc[0]) if not match.empty else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plan_overview(plan_omnibus: pd.DataFrame) -> pd.DataFrame:
    """Compact reading sheet for the plan-aligned omnibus tests."""
    if plan_omnibus.empty:
        return plan_omnibus
    frame = plan_omnibus.copy()
    frame["Outcome_Label"] = frame["Outcome"].map(OUTCOME_DISPLAY).fillna(frame["Outcome"])
    frame["Plan_Primary_Significant"] = frame["Plan_Primary_p"] < 0.05
    frame["Read_Posthoc"] = np.where(
        frame["Plan_Primary_Significant"],
        "Yes: inspect POSTHOC_5COND; use Bonferroni-adjusted p",
        "No omnibus evidence at alpha=.05",
    )
    columns = [
        "Outcome_Label",
        "Outcome_Group",
        "N_Complete_Participants",
        "Plan_Primary_Test",
        "Plan_Primary_p",
        "Plan_Primary_Effect_Size",
        "Plan_Primary_Effect_Size_Name",
        "Plan_Primary_Effect_Magnitude",
        "Plan_Primary_Significant",
        "Mauchly_p",
        "Sphericity_Violated_p_lt_0_05",
        "Greenhouse_Geisser_Epsilon",
        "RM_ANOVA_F",
        "Reported_df1",
        "Reported_df2",
        "RM_ANOVA_Selected_p",
        "RM_ANOVA_Selected_p_Source",
        "Partial_Eta_Squared",
        "Friedman_Chi_Square",
        "Friedman_p",
        "Kendalls_W",
        "Read_Posthoc",
    ]
    return frame[columns]


def condition_key_frame() -> pd.DataFrame:
    rows = []
    for current_condition, label in CONDITION_HEADERS.items():
        rows.append(
            {
                "Current_Data_Condition_Num": current_condition,
                "Current_Data_Label": label,
                "IRB_Plan_Condition_Num": IRB_PLAN_CONDITION_NUMBERS[current_condition],
                "Order_TXT_Uses": "Current data condition number",
            }
        )
    return pd.DataFrame(rows)


def wide_condition_overview(
    master: pd.DataFrame,
    condition_tests: pd.DataFrame,
) -> pd.DataFrame:
    """Outcome blocks in which each of Conditions 1-5 occupies one row."""
    long_means = readable_means(master, "Condition_Num")
    test_summary = readable_main_results(condition_tests).set_index("Outcome")
    rows: list[list[object]] = []

    for outcome in OUTCOMES:
        outcome_means = long_means[long_means["Outcome"] == outcome].set_index("Condition_Num")
        rows.append([OUTCOME_DISPLAY.get(outcome, outcome), "", "", ""])
        rows.append(["Condition", "Mean", "SD", "N participants"])
        for condition_num, header in CONDITION_HEADERS.items():
            if condition_num in outcome_means.index:
                mean = float(outcome_means.at[condition_num, "Mean_of_Participant_Means"])
                sd = float(outcome_means.at[condition_num, "SD_of_Participant_Means"])
                n = int(outcome_means.at[condition_num, "N_Participants"])
                rows.append([header, mean, sd, n])
            else:
                rows.append([header, math.nan, math.nan, 0])
        rows.append(["Model p-values", "Condition", "Trial trend", "Condition x Trial"])
        if outcome in test_summary.index:
            rows.append(
                [
                    "p",
                    test_summary.at[outcome, "Condition_p"],
                    test_summary.at[outcome, "Trial_Trend_p"],
                    test_summary.at[outcome, "Condition_x_Trial_p"],
                ]
            )
        else:
            rows.append(["p", math.nan, math.nan, math.nan])
        rows.append([None, None, None, None])

    return pd.DataFrame(rows)


def anova_condition_overview(master: pd.DataFrame, omnibus: pd.DataFrame) -> pd.DataFrame:
    """Keep the requested one-condition-per-row layout, now with ANOVA results."""
    rows = []
    for _, result in omnibus.iterrows():
        outcome = result["Outcome"]
        wide = complete_condition_matrix(prepare_outcome(master, outcome, [1,2,3,4,5]), outcome)
        rows.append([OUTCOME_DISPLAY[outcome], None, None, None])
        rows.append(["Condition", "Mean", "SD", "N participants"])
        for condition in wide:
            rows.append([CONDITION_HEADERS[condition], wide[condition].mean(),
                         wide[condition].std(ddof=1), len(wide)])
        rows.append(["ANOVA", "F", "p", "Partial eta squared"])
        rows.append([result["Plan_Primary_Test"], result["RM_ANOVA_F"],
                     result["Plan_Primary_p"], result["Partial_Eta_Squared"]])
        rows.append(["Reported df", result["Reported_df1"], result["Reported_df2"], None])
        rows.append(["Friedman sensitivity p", result["Friedman_p"], None, None])
        rows.append([None]*4)
    return pd.DataFrame(rows)


def participant_condition_audit(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in OUTCOMES:
        if outcome not in master:
            continue
        data = prepare_outcome(master, outcome, [1,2,3,4,5])
        included5 = set(complete_condition_matrix(data, outcome).index)
        included4 = set(complete_condition_matrix(data, outcome, [1,2,3,4]).index)
        for (participant, condition), group in data.groupby(["Participant_ID", "Condition_Num"]):
            rows.append({"Participant_ID": participant, "Condition_Num": condition, "Outcome": outcome,
                         "Condition_Mean": group[outcome].mean(), "N_Eligible_Trials": len(group),
                         "Trial_Numbers": ",".join(map(str, sorted(group.Trial_Num.astype(int)))),
                         "In_5cond_ANOVA": participant in included5,
                         "In_2x2_ANOVA": participant in included4 and condition in [1,2,3,4]})
    return pd.DataFrame(rows)


def p_text(value: float) -> str:
    return "NA" if not math.isfinite(value) else ("<.001" if value < .001 else f"{value:.3f}")


def interpretation_report(master: pd.DataFrame, omnibus: pd.DataFrame, posthoc: pd.DataFrame,
                          factorial: pd.DataFrame, simple: pd.DataFrame) -> str:
    lines = [
        "# 반복측정 ANOVA: 방법과 현재 결과", "",
        "참가자 한 명마다 별도로 검정하는 분석이 아니다. 동일 참가자의 조건별 값을 짝지은 뒤, 전체 참가자에서 조건 효과를 검정한다.", "",
        f"현재 master: {master.Participant_ID.nunique()}명, {len(master)}개 기록된 trial. outcome별 표본수는 아래 표에 표시한다.",
        "참가자×조건 안에서 성공·구조정상·비결측 trial의 산술평균을 계산한다. 5조건 ANOVA는 다섯 조건이 모두 있는 참가자, 2×2는 개입 네 조건이 모두 있는 참가자를 사용한다.",
        "조건별 대표값이 trial 중앙값인 변수도, 조건 수준에서는 그 trial 중앙값들의 산술평균이다.", "",
        "주 분석은 5수준 one-way repeated-measures ANOVA이다. Mauchly p<.05이면 Greenhouse–Geisser 보정 자유도와 p를 보고한다. 정규성 p로 검정법을 자동 전환하지 않는다.",
        "정규성은 참가자별 조건값·Helmert 대비·대응 차이의 Shapiro 및 이상치로 진단한다. pooled residual Shapiro는 서로 의존하므로 참고값일 뿐이다. Friedman/Wilcoxon 결과는 민감도 분석이다.",
        "유의한 omnibus 이후, 같은 완전자료 참가자에 대한 10쌍 대응표본 t검정과 Bonferroni 보정을 사용한다. 표시된 보정 CI는 쌍별 99.5% CI로, 10쌍 family-wise 95%를 목표로 한다.",
        "추가 2×2 repeated-measures ANOVA는 Leadership(System/Worker)×Adjustment(LLM/Rule)이다. 각 효과는 1 자유도로 F=t²이며, 효과별 참가자 변동을 오차로 사용한다. 구형성 보정은 필요하지 않다.",
        "2×2 상호작용이 유의하면 네 단순효과를 Bonferroni(4쌍) 보정해 해석한다. 주효과는 다른 요인을 평균한 차이이며 모든 하위 조건에 똑같이 적용되는 효과가 아니다.", "",
        "현재 데이터 번호: C1 System-LLM / C2 System-Rule / C3 Worker-LLM / C4 Worker-Rule / C5 Control. 계획서 번호는 CONDITION_KEY에 별도 표시.", "",
        "## 5조건 ANOVA", "",
        "| Outcome | N | F(df1,df2) | 보정 선택 p | partial eta² | Friedman p |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for _, row in omnibus.iterrows():
        lines.append(f"| {OUTCOME_DISPLAY[row.Outcome]} | {int(row.N_Complete_Participants)} | {row.RM_ANOVA_F:.3f} ({row.Reported_df1:.2f}, {row.Reported_df2:.2f}) | {p_text(row.Plan_Primary_p)} | {row.Partial_Eta_Squared:.3f} | {p_text(row.Friedman_p)} |")
    lines += ["", "유의한 omnibus는 적어도 일부 조건 평균이 다르다는 뜻이다. 비유의 결과는 동등성을 입증하지 않는다. 아래 사후검정의 음수는 앞 조건이 더 낮다는 뜻이며, 낮은 값이 항상 더 좋은 것은 아니다.", "", "## 유의한 사후검정", "",
              "| Outcome | 조건 A−B | 평균차 | Bonferroni CI | 보정 p |", "|---|---|---:|---|---:|"]
    for _, row in posthoc.iterrows():
        if row.Plan_Primary_Posthoc_Eligible and row.Plan_Posthoc_p_Bonferroni < .05:
            lines.append(f"| {OUTCOME_DISPLAY[row.Outcome]} | {row.Contrast} | {row.Mean_Paired_Difference_A_minus_B:.3f} | [{row.Bonferroni_CI_Low:.3f}, {row.Bonferroni_CI_High:.3f}] | {p_text(row.Plan_Posthoc_p_Bonferroni)} |")
    lines += ["", "## 2×2 반복측정 ANOVA", "", "| Outcome | 효과 | 평균 대비 | F | p | partial eta² |", "|---|---|---:|---:|---:|---:|"]
    for _, row in factorial.iterrows():
        lines.append(f"| {OUTCOME_DISPLAY[row.Outcome]} | {row.Term} | {row.Estimate:.3f} | {row.F:.3f} | {p_text(row.p_value)} | {row.Partial_Eta_Squared:.3f} |")
    lines += ["", "## 유의한 상호작용의 단순효과", "", "| Outcome | 비교 | 평균차 | 보정 p |", "|---|---|---:|---:|"]
    for _, row in simple.iterrows():
        if row.Interaction_Followup_Eligible and row.p_Bonferroni_4 < .05:
            lines.append(f"| {OUTCOME_DISPLAY[row.Outcome]} | {row.Contrast} | {row.Estimate:.3f} | {p_text(row.p_Bonferroni_4)} |")
    lines += ["", "## 현재 자료에서 읽는 방법과 해석", ""]
    for outcome in ["Task_Time_Excluding_Observed_Speech_Wait_s", "Work_Time_s",
                    "Work_Angle_Median_deg", "Work_Risk_Ratio"]:
        selected = factorial[(factorial.Outcome == outcome) & (factorial.Term == "Adjustment: LLM - Rule")]
        if not selected.empty:
            r = selected.iloc[0]
            lines.append(f"- {OUTCOME_DISPLAY[outcome]}: LLM−Rule의 참가자별 평균 차이는 {r.Estimate:.3f}, F(1,{int(r.df2)})={r.F:.3f}, p={p_text(r.p_value)}. 음수이면 주도권을 평균했을 때 LLM에서 더 낮다는 뜻이다.")
    for outcome, group in factorial.groupby("Outcome", sort=False):
        interaction = group[group.Term == "Leadership x Adjustment"].iloc[0]
        if interaction.p_value < .05:
            followups = simple[(simple.Outcome == outcome) & (simple.p_Bonferroni_4 < .05)]
            lines.append(f"- {OUTCOME_DISPLAY[outcome]}: 상호작용 p={p_text(interaction.p_value)}. 조정 방식의 효과가 주도권에 따라 다를 가능성이 있다. 보정 후 유의한 단순효과는 {len(followups)}개이며, omnibus 비유의와 상호작용 유의가 함께 나올 수 있다(서로 다른 가설).")
    lines += ["", "구체적 대비는 omnibus보다 특정 패턴을 직접 검정하므로, 개별 조건쌍이 비유의여도 평균 주효과가 유의할 수 있다. 특히 같은 조정 방식의 System/Worker 쌍이 비유의라는 이유로 Leadership 효과가 전혀 없다고 단정하지 않는다.",
              "어깨각/위험비율 감소는 현재 정의한 자세 노출 지표의 감소다. 근골격계 손상 감소 자체를 검증한 것은 아니다. P90−P10 증가가 함께 나타날 수 있어 모든 자세 안정성이 좋아졌다고 묶어 말하지 않는다."]
    lines += ["", "## 해석 범위", "",
        "시간·자세 결과는 성공한 trial에 조건부이다. 조건마다 성공 trial 수와 목표각 조정 경로가 달라, 조건 평균은 동일 목표각에서의 비교가 아니다. TRIAL_TARGETS와 PARTICIPANT_MEANS에서 확인할 수 있다.",
        "Trial 변화는 목표각 조정과 함께 일어나므로 순수한 학습·피로 효과로 해석할 수 없다. 실제 조건 수행 위치를 보정한 PERIOD_SENSITIVITY는 별도 고정효과 회귀이며 ANOVA와 다른 분석이다.",
        "COMPLETION의 비율 분모는 CSV에 기록된 시도 수이다. 시행되지 않았거나 기록이 없는 후속 trial까지 포함하는 계획된 25회 완료율은 아니다.",
        "12개 outcome 및 2×2의 여러 효과 전체에 대한 다중검정 보정은 하지 않았다. 결과를 본 뒤 유의한 지표를 사전 지정 주지표처럼 보고하지 않는다. Target 오차의 5조건 분석에는 C5의 130도 기준도 포함된다.",
        "이전 회귀 결과는 LEGACY 시트에 보존했다. 평균 수준 ANOVA와 Trial 3의 조건 효과는 서로 다른 질문이다. 순서 보정 회귀와 p가 달라도 그 차이를 모두 순서효과 때문이라고 단정할 수 없다.",
        "이 파일은 분석 방법을 바꾼 현재 데이터의 재분석이다. 계획서에 없던 세부 요약 규칙·2×2 분석과 이번 주 분석 지정은 분석 방법에 투명하게 기록한다.", "",
        "계산 참고: https://pingouin-stats.org/generated/pingouin.rm_anova.html", "",
    ]
    return "\n".join(lines)


def readable_means(master: pd.DataFrame, group_column: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for outcome in [name for name in OUTCOMES if name in master.columns]:
        data = prepare_outcome(master, outcome, [1, 2, 3, 4, 5])
        participant_means = (
            data.groupby(["Participant_ID", group_column], observed=True)[outcome]
            .mean()
            .reset_index()
        )
        for group_value, group in participant_means.groupby(group_column, observed=True):
            values = group[outcome].dropna().to_numpy(float)
            rows.append(
                {
                    "Outcome": outcome,
                    "Outcome_Group": OUTCOMES[outcome],
                    group_column: int(group_value),
                    "N_Participants": len(values),
                    "Mean_of_Participant_Means": float(np.mean(values)) if len(values) else math.nan,
                    "SD_of_Participant_Means": float(np.std(values, ddof=1)) if len(values) > 1 else math.nan,
                    "Median_of_Participant_Means": float(np.median(values)) if len(values) else math.nan,
                }
            )
    return pd.DataFrame(rows)


def style_condition_overview(worksheet) -> None:
    outcome_names = set(OUTCOME_DISPLAY.values())
    for row_index in range(1, worksheet.max_row + 1):
        first_value = worksheet.cell(row_index, 1).value
        if first_value is None:
            worksheet.row_dimensions[row_index].height = 8
            continue
        if str(first_value) in outcome_names:
            for column_index in range(1, 5):
                cell = worksheet.cell(row_index, column_index)
                cell.font = Font(bold=True, size=12)
            worksheet.merge_cells(start_row=row_index, start_column=1, end_row=row_index, end_column=4)
            worksheet.row_dimensions[row_index].height = 24
        elif first_value == "Condition":
            for column_index in range(1, 5):
                cell = worksheet.cell(row_index, column_index)
                cell.font = Font(bold=True)
                cell.alignment = Alignment(horizontal="center")
        elif str(first_value).startswith("Cond"):
            for column_index in range(1, 5):
                cell = worksheet.cell(row_index, column_index)
                cell.number_format = "0.000" if column_index in (2, 3) else "0"
                cell.alignment = Alignment(horizontal="center")
        elif first_value in {"Model p-values", "ANOVA"}:
            for column_index in range(1, 5):
                cell = worksheet.cell(row_index, column_index)
                cell.font = Font(bold=True)
                cell.alignment = Alignment(horizontal="center", wrap_text=True)
        elif first_value in {"Greenhouse-Geisser corrected", "Uncorrected RM-ANOVA"}:
            worksheet.cell(row_index, 3).number_format = "0.000E+00"
            worksheet.cell(row_index, 2).number_format = "0.000"
            worksheet.cell(row_index, 4).number_format = "0.000"
        elif first_value == "Friedman sensitivity p":
            worksheet.cell(row_index, 2).number_format = "0.000E+00"
        elif first_value == "p":
            for column_index in range(2, 5):
                cell = worksheet.cell(row_index, column_index)
                cell.number_format = "0.000E+00"
                cell.alignment = Alignment(horizontal="center")
                if isinstance(cell.value, (int, float)) and cell.value < 0.05:
                    cell.font = Font(bold=True)

    worksheet.column_dimensions["A"].width = 34
    for column in ("B", "C", "D"):
        worksheet.column_dimensions[column].width = 20
    worksheet.freeze_panes = None
    worksheet.auto_filter.ref = None


def autosize_workbook(writer: pd.ExcelWriter) -> None:
    for worksheet in writer.book.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for column_cells in worksheet.columns:
            width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
            worksheet.column_dimensions[column_cells[0].column_letter].width = min(max(width + 2, 10), 42)
        for column in worksheet.columns:
            header = str(column[0].value or "").lower()
            for cell in column[1:]:
                if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                    cell.number_format = "0.000E+00" if ("_p" in header or header.startswith("p_")) else "0.000"


def main() -> None:
    root = choose_root_folder()
    if root is None:
        print("No folder selected. Exiting.")
        return
    run_analysis(root)


def run_analysis(root: Path) -> Path:
    """Reproducible entry point; double-click/normal execution still opens the chooser."""
    master_path = root / MASTER_DIR_NAME / MASTER_FILENAME
    if not master_path.exists():
        raise FileNotFoundError(f"Stage 2 master not found: {master_path}")

    master = pd.read_csv(master_path, encoding="utf-8-sig", dtype={"Participant_ID": str})
    if master.duplicated(["Participant_ID", "Condition_Num", "Trial_Num"]).any():
        raise ValueError("Duplicate participant-condition-trial keys in master; resolve before ANOVA.")
    condition_order, order_check = load_condition_order(root, master)
    available_outcomes = [outcome for outcome in OUTCOMES if outcome in master.columns]
    descriptive: list[dict[str, object]] = []
    condition_tests: list[dict[str, object]] = []
    factorial_models: list[dict[str, object]] = []
    control_comparisons: list[dict[str, object]] = []
    factorial_contrasts: list[dict[str, object]] = []
    plan_omnibus: list[dict[str, object]] = []
    plan_posthoc: list[dict[str, object]] = []
    period_sensitivity: list[dict[str, object]] = []
    factorial_anova, simple_effects, diagnostics = [], [], []

    for outcome in available_outcomes:
        data = prepare_outcome(master, outcome, [1, 2, 3, 4, 5])
        descriptive.extend(descriptive_rows(master, outcome))
        condition_tests.extend(condition_trial_model(data, outcome))
        factorial_models.extend(factorial_model(data, outcome))
        control_rows, contrast_rows = participant_contrasts(data, outcome)
        control_comparisons.extend(control_rows)
        factorial_contrasts.extend(contrast_rows)
        omnibus_row, posthoc_rows = repeated_measures_analysis(data, outcome)
        if omnibus_row is not None:
            plan_omnibus.append(omnibus_row)
        plan_posthoc.extend(posthoc_rows)
        period_sensitivity.extend(period_sensitivity_model(data, outcome, condition_order))
        factorial_rows, simple_rows = factorial_rm_anova(data, outcome)
        factorial_anova.extend(factorial_rows)
        simple_effects.extend(simple_rows)
        diagnostics.extend(normality_diagnostics(data, outcome))

    condition_tests_frame = pd.DataFrame(condition_tests)
    factorial_models_frame = pd.DataFrame(factorial_models)
    factorial_contrasts_frame = pd.DataFrame(factorial_contrasts)
    control_comparisons_frame = pd.DataFrame(control_comparisons)
    plan_omnibus_frame = pd.DataFrame(plan_omnibus)
    plan_posthoc_frame = pd.DataFrame(plan_posthoc)
    period_sensitivity_frame = pd.DataFrame(period_sensitivity)
    factorial_anova_frame = pd.DataFrame(factorial_anova)
    simple_effects_frame = pd.DataFrame(simple_effects)
    guide = pd.DataFrame(
        [
            ("ANOVA_SUMMARY / ANOVA_5COND", "5조건 반복측정 ANOVA가 주 분석. Mauchly p<.05이면 GG 보정. 정규성에 따라 검정법을 자동 전환하지 않음."),
            ("POSTHOC_5COND", "유의한 ANOVA 이후 10쌍 대응표본 t검정. Plan_Posthoc_p_Bonferroni를 확인. CI는 10쌍 보정 99.5% 쌍별 CI."),
            ("ANOVA_2X2", "Leadership × Adjustment의 실제 2×2 반복측정 ANOVA. 각 효과 1df, F=t², 참가자×효과 오차 사용."),
            ("SIMPLE_EFFECTS_2X2", "2×2 상호작용이 유의할 때 확인할 네 단순효과. p_Bonferroni_4 사용."),
            ("NORMALITY_DIAGNOSTICS", "참가자별 조건값과 Helmert 대비의 정규성·이상치 진단. pooled residual Shapiro는 독립성 부족으로 선택 기준에 사용하지 않음."),
            ("PARTICIPANT_MEANS", "ANOVA에 쓰는 실제 참가자×조건 평균, 성공 trial 수와 번호, 분석 포함 범위."),
            ("PERIOD_SENSITIVITY", "참가자 순서 txt의 실제 조건 수행 위치(1~5번째)를 보정한 민감도 분석. Trial_Num과 Condition_Period는 다른 변수."),
            ("RESULT_OVERVIEW", "먼저 볼 시트. 조건당 한 행, outcome당 한 블록. 같은 완전자료 참가자의 Mean/SD/N과 주 분석 ANOVA p 표시."),
            ("CONDITION_MEANS", "성공 trial을 참가자-조건 안에서 먼저 평균하여 참가자에게 동일 가중치를 준 조건별 기술통계."),
            ("TRIAL_MEANS", "조건들을 합쳐 Trial 1~5의 참가자 가중 기술통계."),
            ("TRIAL_TARGETS", "조건×Trial별 목표 어깨각. 조건마다 목표각 변화 경로가 달라 Trial 추세가 순수 학습·피로 효과가 아님을 확인."),
            ("LEGACY_2X2 / LEGACY_MAIN", "이전 trial-level 고정효과 회귀. ANOVA와 다른 결과이며 보조 확인용."),
            ("LEGACY_CONTROL", "이전 네 Control 대비 Holm 보정 결과. 현재 주 사후검정은 POSTHOC_5COND의 10쌍 Bonferroni."),
            ("CONDITION_KEY", "계획서와 현재 데이터의 서로 다른 Condition 번호 교차표. 모든 계산은 현재 데이터 번호를 사용."),
            ("ORDER_CHECK / ORDER_MAP", "순서 파일 포함범위, 균형 상태와 Participant x Condition별 실제 수행 period."),
            ("Current analysis unit", "Participant x Condition x Trial; frame row를 독립 표본으로 사용하지 않음."),
            ("Plan analysis unit", "Participant x Condition; 여러 성공 trial은 조건 안에서 평균하고 5조건 완전자료 참가자만 사용."),
            ("Continuous inclusion", "Trial_Completed=True, Label_Structure_OK=True이고 outcome이 결측이 아닌 trial만 사용."),
            ("Current 5-condition model", "참가자 고정효과 + effect-coded Condition + centered linear Trial + interaction; SE는 participant-clustered."),
            ("Trial interpretation warning", "Trial_Num은 목표각 조정 단계와 결합되어 있음. Trial/Condition x Trial p를 학습 또는 피로 효과로 단독 해석하지 않음."),
            ("Success-only estimand", "시간·자세 연속형 결과는 성공한 trial에서의 조건부 결과임. 실패/중단 효과는 COMPLETION에서 별도로 확인."),
            ("Normality / sensitivity", "분포·이상치와 Friedman 결과를 함께 확인. Shapiro p만으로 ANOVA/Friedman을 자동 선택하지 않음."),
            ("Plan sphericity", "Mauchly p<.05이면 구형성 위반으로 보고 RM_ANOVA_Selected_p에 Greenhouse-Geisser 보정 p를 사용."),
            ("Post-hoc", "ANOVA 유의 후 Paired_t_p_Bonferroni_10을 주 결과로 해석. Wilcoxon은 별도 민감도 결과."),
            ("Participant meaning", "한 명씩 따로 ANOVA하지 않음. 참가자 내 5조건을 짝지어 전체 참가자에서 조건 효과를 검정."),
            ("Multiplicity", "조건쌍은 보정하지만 서로 다른 outcome 12개 사이 p값은 보정하지 않음. 최종 primary outcome 사전 지정 필요."),
        ],
        columns=["Sheet_or_rule", "How_to_read"],
    )

    output_dir = root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILENAME
    temporary_path = output_path.with_name(f"{output_path.stem}.__writing__.xlsx")
    try:
        with pd.ExcelWriter(temporary_path, engine="openpyxl") as writer:
            anova_condition_overview(master, plan_omnibus_frame).to_excel(
                writer, sheet_name="RESULT_OVERVIEW", index=False, header=False
            )
            guide.to_excel(writer, sheet_name="HOW_TO_READ", index=False)
            plan_overview(plan_omnibus_frame).to_excel(writer, sheet_name="ANOVA_SUMMARY", index=False)
            plan_omnibus_frame.to_excel(writer, sheet_name="ANOVA_5COND", index=False)
            plan_posthoc_frame.to_excel(writer, sheet_name="POSTHOC_5COND", index=False)
            factorial_anova_frame.to_excel(writer, sheet_name="ANOVA_2X2", index=False)
            simple_effects_frame.to_excel(writer, sheet_name="SIMPLE_EFFECTS_2X2", index=False)
            pd.DataFrame(diagnostics).to_excel(writer, sheet_name="NORMALITY_DIAGNOSTICS", index=False)
            participant_condition_audit(master).to_excel(writer, sheet_name="PARTICIPANT_MEANS", index=False)
            period_sensitivity_frame.to_excel(writer, sheet_name="PERIOD_SENSITIVITY", index=False)
            condition_key_frame().to_excel(writer, sheet_name="CONDITION_KEY", index=False)
            order_check.to_excel(writer, sheet_name="ORDER_CHECK", index=False)
            condition_order.to_excel(writer, sheet_name="ORDER_MAP", index=False)
            readable_main_results(condition_tests_frame).to_excel(writer, sheet_name="LEGACY_MAIN", index=False)
            readable_means(master, "Condition_Num").to_excel(writer, sheet_name="CONDITION_MEANS", index=False)
            readable_means(master, "Trial_Num").to_excel(writer, sheet_name="TRIAL_MEANS", index=False)
            target_trajectory_summary(master).to_excel(writer, sheet_name="TRIAL_TARGETS", index=False)
            factorial_models_frame.to_excel(writer, sheet_name="LEGACY_2X2", index=False)
            control_comparisons_frame.to_excel(writer, sheet_name="LEGACY_CONTROL", index=False)
            completion_summary(master).to_excel(writer, sheet_name="COMPLETION", index=False)
            pd.DataFrame(descriptive).to_excel(writer, sheet_name="DETAIL_DESCRIPTIVE", index=False)
            condition_tests_frame.to_excel(writer, sheet_name="DETAIL_CONDITION_MODEL", index=False)
            factorial_contrasts_frame.to_excel(writer, sheet_name="DETAIL_2X2_CONTRAST", index=False)
            autosize_workbook(writer)
            style_condition_overview(writer.book["RESULT_OVERVIEW"])
        if output_path.exists():
            history_dir = output_dir / "history"
            history_dir.mkdir(exist_ok=True)
            shutil.copy2(output_path, history_dir / f"{output_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.xlsx")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    report_path = output_dir / "ANOVA_methods_and_interpretation_ko.md"
    report_path.write_text(interpretation_report(master, plan_omnibus_frame, plan_posthoc_frame,
                                               factorial_anova_frame, simple_effects_frame), encoding="utf-8")

    print("Done")
    print(f"- Outcomes analyzed: {len(available_outcomes)}")
    print(f"- 5-condition omnibus rows: {len(condition_tests)}")
    print(f"- 2x2 model rows: {len(factorial_models)}")
    print(f"- Control-comparison rows: {len(control_comparisons)}")
    print(f"- Plan RM-ANOVA outcomes: {len(plan_omnibus)}")
    print(f"- Plan post-hoc rows: {len(plan_posthoc)}")
    print(f"- Period-sensitivity rows: {len(period_sensitivity)}")
    print(f"- 2x2 repeated-measures ANOVA rows: {len(factorial_anova)}")
    print(f"- Within-subject workbook: {output_path}")
    print(f"- Methods and interpretation: {report_path}")
    return output_path


if __name__ == "__main__":
    main()
