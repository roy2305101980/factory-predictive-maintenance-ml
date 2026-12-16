"""Domain-grounded preventive maintenance advisor and downtime cost calculator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class MaintenanceAction:
    """Single prioritized preventive maintenance recommendation."""

    code: str
    priority: str  # CRITICAL, HIGH, MEDIUM, ROUTINE
    subsystem: str
    trigger_reason: str
    action_steps: str


@dataclass(frozen=True)
class RiskAssessment:
    """Complete risk, financial impact, and maintenance prescription."""

    failure_probability: float
    threshold: float
    risk_tier: str
    predicted_failure: bool
    unplanned_failure_cost: float
    expected_cost_at_risk: float
    preventive_maintenance_cost: float
    net_expected_savings: float
    action_recommended: bool
    actions: list[MaintenanceAction]


# AI4I 2020 physical overstrain limits by product quality tier (Torque * Tool wear [Nm·min])
OVERSTRAIN_LIMITS_NM_MIN: dict[str, float] = {
    "L": 11000.0,
    "M": 12000.0,
    "H": 13000.0,
}


def classify_risk_tier(failure_prob: float, threshold: float) -> str:
    """Map predicted failure probability to an operational plant risk tier."""
    if failure_prob >= max(0.70, threshold + 0.25):
        return "CRITICAL"
    if failure_prob >= threshold:
        return "HIGH"
    if failure_prob >= max(0.10, threshold * 0.45):
        return "MODERATE"
    return "LOW"


def evaluate_maintenance_plan(
    failure_prob: float,
    threshold: float,
    machine_type: str,
    features: Mapping[str, float],
    shap_contributions: Mapping[str, float] | None = None,
    downtime_hours: float = 4.0,
    hourly_downtime_cost: float = 2500.0,
    emergency_repair_cost: float = 1500.0,
    preventive_cost: float = 450.0,
) -> RiskAssessment:
    """Compute financial cost-at-risk and exact preventive maintenance actions."""
    prob = float(min(max(failure_prob, 0.0), 1.0))
    unplanned_cost = float(downtime_hours * hourly_downtime_cost + emergency_repair_cost)
    expected_risk_cost = prob * unplanned_cost
    net_savings = expected_risk_cost - preventive_cost
    risk_tier = classify_risk_tier(prob, threshold)
    predicted_failure = prob >= threshold

    actions: list[MaintenanceAction] = []

    temp_diff = float(features["Temp_Diff_K"])
    rpm = float(features["Rotational_Speed_rpm"])
    power_w = float(features["Mechanical_Power_W"])
    tool_wear = float(features["Tool_Wear_min"])
    tool_strain = float(features["Tool_Strain_Nm_min"])
    torque = float(features["Torque_Nm"])
    overstrain_limit = OVERSTRAIN_LIMITS_NM_MIN.get(machine_type, 11000.0)

    # 1. Heat Dissipation Failure (HDF) envelope check
    if temp_diff < 8.6 or (temp_diff < 9.5 and rpm < 1400):
        priority = "CRITICAL" if (temp_diff < 8.6 and rpm < 1380) else "HIGH"
        actions.append(
            MaintenanceAction(
                code="HDF-COOL",
                priority=priority,
                subsystem="Thermal & Cooling System",
                trigger_reason=(
                    f"Low thermal gradient (ΔT = {temp_diff:.2f} K) at {rpm:.0f} rpm "
                    "reduces convective heat dissipation."
                ),
                action_steps=(
                    "Inspect enclosure cooling fans and heat-exchanger fins for blockage; "
                    "verify coolant flow rate and increase spindle airflow before next cycle."
                ),
            )
        )

    # 2. Power Failure (PWF) envelope check (nominal 3,500 W - 9,000 W)
    if power_w < 3500.0 or power_w > 9000.0 or power_w > 8200.0:
        if power_w > 9000.0 or power_w < 3500.0:
            priority = "CRITICAL"
            detail = f"outside safe 3,500–9,000 W envelope ({power_w:,.0f} W)"
        else:
            priority = "MEDIUM"
            detail = f"approaching upper 9,000 W power ceiling ({power_w:,.0f} W)"
        actions.append(
            MaintenanceAction(
                code="PWF-DRIVE",
                priority=priority,
                subsystem="Spindle Drive & Power Bus",
                trigger_reason=f"Mechanical power is {detail}.",
                action_steps=(
                    "Audit VFD drive current draw and torque-speed setpoint; rebalance feed "
                    "rate and spindle RPM to keep mechanical power within 4,000–8,200 W."
                ),
            )
        )

    # 3. Overstrain Failure (OSF) check
    strain_ratio = tool_strain / overstrain_limit
    if strain_ratio >= 0.85:
        priority = "CRITICAL" if strain_ratio >= 1.0 else "HIGH"
        actions.append(
            MaintenanceAction(
                code="OSF-LOAD",
                priority=priority,
                subsystem="Chuck / Cutting Load Assembly",
                trigger_reason=(
                    f"Tool strain ({tool_strain:,.0f} Nm·min) is at {strain_ratio * 100:.0f}% "
                    f"of Tier-{machine_type} limit ({overstrain_limit:,.0f} Nm·min)."
                ),
                action_steps=(
                    "Reduce cutting depth / feed torque immediately and inspect chuck bearings "
                    "and tool holder alignment for overload stress."
                ),
            )
        )

    # 4. Tool Wear Failure (TWF) check
    if tool_wear >= 180.0:
        priority = "CRITICAL" if tool_wear >= 200.0 else "HIGH"
        actions.append(
            MaintenanceAction(
                code="TWF-TOOL",
                priority=priority,
                subsystem="Cutting Tooling",
                trigger_reason=(
                    f"Cumulative tool wear ({tool_wear:.0f} min) is in the end-of-life zone "
                    "(200–240 min failure window)."
                ),
                action_steps=(
                    "Schedule immediate tool bit swap at next part changeover; inspect insert "
                    "flank wear and reset tool-wear counter after replacement."
                ),
            )
        )

    # 5. SHAP-driven check if ML flags risk without tripping a hard physics rule
    if not actions and (predicted_failure or risk_tier in {"MODERATE", "HIGH", "CRITICAL"}):
        top_driver = "sensor anomaly"
        if shap_contributions:
            positive_drivers = [
                (k, v) for k, v in shap_contributions.items() if v > 0
            ]
            if positive_drivers:
                top_feat, top_val = max(positive_drivers, key=lambda kv: kv[1])
                top_driver = f"{top_feat} (+{top_val:.2f} log-odds impact)"
        actions.append(
            MaintenanceAction(
                code="ML-INSPECT",
                priority="HIGH" if predicted_failure else "MEDIUM",
                subsystem="Predictive Anomaly Inspection",
                trigger_reason=(
                    f"Model elevated failure risk to {prob * 100:.1f}% driven primarily by {top_driver}."
                ),
                action_steps=(
                    f"Run targeted diagnostic check on parameters related to {top_driver}; "
                    f"verify torque ({torque:.1f} Nm) and vibration baseline during idle spin."
                ),
            )
        )

    if not actions:
        actions.append(
            MaintenanceAction(
                code="NOMINAL-OK",
                priority="ROUTINE",
                subsystem="All Monitored Subsystems",
                trigger_reason=(
                    f"All physical envelopes nominal (ΔT={temp_diff:.1f} K, "
                    f"Power={power_w:,.0f} W, Strain={tool_strain:,.0f} Nm·min)."
                ),
                action_steps=(
                    "Continue normal production schedule; maintain standard end-of-shift "
                    "lubrication and telemetry logging."
                ),
            )
        )

    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "ROUTINE": 3}
    actions.sort(key=lambda item: priority_order.get(item.priority, 99))

    return RiskAssessment(
        failure_probability=prob,
        threshold=float(threshold),
        risk_tier=risk_tier,
        predicted_failure=predicted_failure,
        unplanned_failure_cost=unplanned_cost,
        expected_cost_at_risk=expected_risk_cost,
        preventive_maintenance_cost=float(preventive_cost),
        net_expected_savings=net_savings,
        action_recommended=predicted_failure or expected_risk_cost > preventive_cost,
        actions=actions,
    )
