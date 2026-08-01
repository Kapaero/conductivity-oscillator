
from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class OscillatorParams:
    r1_ohm: float
    r2_ohm: float
    r3_ohm: float
    c_f: float
    u_sat_v: float

    @property
    def total_feedback_ohm(self) -> float:
        return self.r1_ohm + self.r2_ohm + self.r3_ohm

    @property
    def alpha(self) -> float:
        return self.r1_ohm / self.total_feedback_ohm

    @property
    def beta(self) -> float:
        return (self.r1_ohm + self.r2_ohm) / self.total_feedback_ohm

    def frequency_hz(self, rx_ohm: float) -> float:
        return self.r1_ohm / (4.0 * (self.r1_ohm + self.r2_ohm) * rx_ohm * self.c_f)

    def period_s(self, rx_ohm: float) -> float:
        return 1.0 / self.frequency_hz(rx_ohm)

    def half_period_s(self, rx_ohm: float) -> float:
        return self.period_s(rx_ohm) / 2.0

    def sensitivity_coefficients(self) -> dict[str, float]:
        denominator = self.r1_ohm + self.r2_ohm
        return {
            "R1": self.r2_ohm / denominator,
            "R2": -self.r2_ohm / denominator,
            "R3": 0.0,
            "C": -1.0,
            "Rx": -1.0,
        }


@dataclass(frozen=True)
class ToleranceParams:
    resistor_pct: float = 1.0
    capacitor_pct: float = 5.0
    rx_pct: float = 2.0
    monte_carlo_samples: int = 1000
    random_seed: int = 42


@dataclass(frozen=True)
class NonIdealParams:
    da1_unity_gain_hz: float = 1e6
    da2_bandwidth_hz: float = 1e6
    da1_slew_rate_v_per_s: float = 1e7
    da2_slew_rate_v_per_s: float = 1e7
    da1_output_limit_v: float = 20.0
    da2_output_limit_v: float = 5.0
    da1_input_offset_v: float = 0.0
    da2_input_offset_v: float = 0.0
    da1_input_bias_a: float = 0.0
    cell_parasitic_cap_f: float = 0.0
    capacitor_esr_ohm: float = 0.0


@dataclass(frozen=True)
class NonIdealCase:
    name: str
    title: str
    params: NonIdealParams


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Idealized simulation of the conductometric relaxation oscillator. "
            "The script exports U1/U2 waveforms for multiple Rx or Gx values."
        )
    )
    parser.add_argument("--r1", type=float, default=300.0, help="R1 in ohms.")
    parser.add_argument("--r2", type=float, default=6800.0, help="R2 in ohms.")
    parser.add_argument("--r3", type=float, default=10000.0, help="R3 in ohms.")
    parser.add_argument("--c", type=float, default=0.33e-6, help="Capacitance C in farads.")
    parser.add_argument(
        "--usat",
        type=float,
        default=5.0,
        help="Comparator saturation voltage magnitude in volts.",
    )
    parser.add_argument(
        "--rx",
        type=float,
        nargs="+",
        default=None,
        help="List of sensor resistances in ohms.",
    )
    parser.add_argument(
        "--gx",
        type=float,
        nargs="+",
        default=None,
        help="List of sensor conductances in siemens. Rx is computed as 1 / Gx.",
    )
    parser.add_argument(
        "--rx-start",
        type=float,
        default=None,
        help="Range start for automatically generated Rx points, in ohms.",
    )
    parser.add_argument(
        "--rx-stop",
        type=float,
        default=None,
        help="Range end for automatically generated Rx points, in ohms.",
    )
    parser.add_argument(
        "--rx-count",
        type=int,
        default=None,
        help="Number of automatically generated Rx points in the range.",
    )
    parser.add_argument(
        "--tol-r-pct",
        type=float,
        default=1.0,
        help="Tolerance of R1, R2 and R3 in percent for sensitivity analysis.",
    )
    parser.add_argument(
        "--tol-c-pct",
        type=float,
        default=5.0,
        help="Capacitor tolerance in percent for sensitivity analysis.",
    )
    parser.add_argument(
        "--tol-rx-pct",
        type=float,
        default=2.0,
        help="Instability of Rx in percent for sensitivity analysis.",
    )
    parser.add_argument(
        "--monte-carlo-samples",
        type=int,
        default=1000,
        help="Number of Monte Carlo samples for tolerance analysis.",
    )
    parser.add_argument(
        "--monte-carlo-seed",
        type=int,
        default=42,
        help="Random seed for Monte Carlo tolerance analysis.",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=4,
        help="Number of full oscillation periods to export for each case.",
    )
    parser.add_argument(
        "--samples-per-half",
        type=int,
        default=200,
        help="Number of samples on each half-period ramp.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("oscillator_results"),
        help="Directory where CSV and plots will be written.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG plots even if matplotlib is available.",
    )
    args, unknown_args = parser.parse_known_args(argv)
    if unknown_args:
        filtered_unknown_args = []
        skip_next = False
        for index, token in enumerate(unknown_args):
            if skip_next:
                skip_next = False
                continue
            if token == "-f":
                if index + 1 < len(unknown_args):
                    skip_next = True
                continue
            if token.endswith(".json") and "kernel-" in token:
                continue
            filtered_unknown_args.append(token)
        if filtered_unknown_args:
            parser.error(f"unrecognized arguments: {' '.join(filtered_unknown_args)}")
    if args.rx and args.gx:
        parser.error("Use either --rx or --gx, not both.")
    if args.rx and any(value is not None for value in (args.rx_start, args.rx_stop, args.rx_count)):
        parser.error("Use either --rx list or --rx-start/--rx-stop/--rx-count range settings.")
    if args.gx and any(value is not None for value in (args.rx_start, args.rx_stop, args.rx_count)):
        parser.error("Use either --gx list or --rx-start/--rx-stop/--rx-count range settings.")
    return args


def build_args(**overrides: float | int | str | bool | Path | list[float] | None) -> list[str]:
    args: list[str] = []
    for key, value in overrides.items():
        option = f"--{key.replace('_', '-')}"
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(option)
            continue
        if isinstance(value, (list, tuple)):
            if value:
                args.append(option)
                args.extend(str(item) for item in value)
            continue
        args.extend([option, str(value)])
    return args


def generate_linear_range(start: float, stop: float, count: int) -> list[float]:
    if count <= 0:
        raise ValueError("Range point count must be positive.")
    if count == 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + step * index for index in range(count)]


def resolve_rx_values(args: argparse.Namespace) -> list[float]:
    if args.gx:
        resolved = []
        for gx_siemens in args.gx:
            if gx_siemens <= 0:
                raise ValueError("Conductance values must be positive.")
            resolved.append(1.0 / gx_siemens)
        return resolved
    if args.rx:
        if any(value <= 0 for value in args.rx):
            raise ValueError("Resistance values must be positive.")
        return args.rx

    start = 1_000.0 if args.rx_start is None else args.rx_start
    stop = 8_000.0 if args.rx_stop is None else args.rx_stop
    count = 10 if args.rx_count is None else args.rx_count
    if start <= 0 or stop <= 0:
        raise ValueError("Range resistance values must be positive.")
    if count < 2:
        raise ValueError("At least two range points are required for linearity estimation.")
    return generate_linear_range(start, stop, count)


def sanitize_case_name(rx_ohm: float) -> str:
    return f"rx_{rx_ohm:.6g}ohm".replace(".", "_").replace("+", "")


def sample_half_cycle(
    params: OscillatorParams,
    rx_ohm: float,
    half_index: int,
    total_halves: int,
    current_time_s: float,
    samples_per_half: int,
) -> tuple[list[dict[str, float | int]], float]:
    sign = 1.0 if half_index % 2 == 0 else -1.0
    next_sign = -sign
    u_out_v = sign * params.u_sat_v
    u1_v = sign * params.alpha * params.u_sat_v
    u4_v = sign * params.beta * params.u_sat_v
    u2_start_v = -u4_v
    slope_v_per_s = u1_v / (rx_ohm * params.c_f)
    half_period_s = params.half_period_s(rx_ohm)

    rows: list[dict[str, float | int]] = []
    for sample_index in range(samples_per_half):
        fraction = sample_index / samples_per_half
        time_s = current_time_s + fraction * half_period_s
        u2_v = u2_start_v + slope_v_per_s * (fraction * half_period_s)
        rows.append(
            {
                "time_s": time_s,
                "half_cycle": half_index,
                "sample_in_half": sample_index,
                "uout_v": u_out_v,
                "u1_v": u1_v,
                "u2_v": u2_v,
                "u3_v": u1_v,
                "u4_v": u4_v,
            }
        )

    switch_time_s = current_time_s + half_period_s
    end_row = {
        "time_s": switch_time_s,
        "half_cycle": half_index,
        "sample_in_half": samples_per_half,
        "uout_v": u_out_v,
        "u1_v": u1_v,
        "u2_v": u4_v,
        "u3_v": u1_v,
        "u4_v": u4_v,
    }
    rows.append(end_row)

    if half_index < total_halves - 1:
        rows.append(
            {
                "time_s": switch_time_s,
                "half_cycle": half_index + 1,
                "sample_in_half": 0,
                "uout_v": next_sign * params.u_sat_v,
                "u1_v": next_sign * params.alpha * params.u_sat_v,
                "u2_v": u4_v,
                "u3_v": next_sign * params.alpha * params.u_sat_v,
                "u4_v": next_sign * params.beta * params.u_sat_v,
            }
        )

    return rows, switch_time_s


def simulate_case(
    params: OscillatorParams,
    rx_ohm: float,
    cycles: int,
    samples_per_half: int,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    current_time_s = 0.0
    total_halves = cycles * 2
    for half_index in range(total_halves):
        half_rows, current_time_s = sample_half_cycle(
            params=params,
            rx_ohm=rx_ohm,
            half_index=half_index,
            total_halves=total_halves,
            current_time_s=current_time_s,
            samples_per_half=samples_per_half,
        )
        rows.extend(half_rows)
    return rows


def write_waveform_csv(path: Path, rows: Iterable[dict[str, float | int]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, summary_rows: Iterable[dict[str, float]]) -> None:
    rows = list(summary_rows)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return math.nan
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return sorted_values[lower_index]
    weight = position - lower_index
    return sorted_values[lower_index] * (1.0 - weight) + sorted_values[upper_index] * weight


def representative_rx_value(rx_values: list[float]) -> float:
    sorted_values = sorted(rx_values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2 == 1:
        return sorted_values[middle]
    return 0.5 * (sorted_values[middle - 1] + sorted_values[middle])


def component_nominal_value(params: OscillatorParams, rx_ohm: float, component: str) -> float:
    mapping = {
        "R1": params.r1_ohm,
        "R2": params.r2_ohm,
        "R3": params.r3_ohm,
        "C": params.c_f,
        "Rx": rx_ohm,
    }
    return mapping[component]


def frequency_with_component_value(
    params: OscillatorParams,
    rx_ohm: float,
    component: str,
    component_value: float,
) -> float:
    if component == "Rx":
        return params.frequency_hz(component_value)

    updated_params = params
    if component == "R1":
        updated_params = replace(params, r1_ohm=component_value)
    elif component == "R2":
        updated_params = replace(params, r2_ohm=component_value)
    elif component == "R3":
        updated_params = replace(params, r3_ohm=component_value)
    elif component == "C":
        updated_params = replace(params, c_f=component_value)
    return updated_params.frequency_hz(rx_ohm)


def numerical_sensitivity(
    params: OscillatorParams,
    rx_ohm: float,
    component: str,
    perturbation_fraction: float = 1e-4,
) -> float:
    nominal_value = component_nominal_value(params, rx_ohm, component)
    nominal_frequency = params.frequency_hz(rx_ohm)
    plus_frequency = frequency_with_component_value(
        params,
        rx_ohm,
        component,
        nominal_value * (1.0 + perturbation_fraction),
    )
    minus_frequency = frequency_with_component_value(
        params,
        rx_ohm,
        component,
        nominal_value * (1.0 - perturbation_fraction),
    )
    return (plus_frequency - minus_frequency) / (2.0 * nominal_frequency * perturbation_fraction)


def build_sensitivity_rows(
    params: OscillatorParams,
    rx_ohm: float,
    tolerance_params: ToleranceParams,
) -> list[dict[str, float]]:
    analytical = params.sensitivity_coefficients()
    tolerance_pct = {
        "R1": tolerance_params.resistor_pct,
        "R2": tolerance_params.resistor_pct,
        "R3": tolerance_params.resistor_pct,
        "C": tolerance_params.capacitor_pct,
        "Rx": tolerance_params.rx_pct,
    }
    rows: list[dict[str, float]] = []
    for component in ("R1", "R2", "R3", "C", "Rx"):
        analytical_value = analytical[component]
        numerical_value = numerical_sensitivity(params, rx_ohm, component)
        tol_pct = tolerance_pct[component]
        rows.append(
            {
                "component": component,
                "nominal_value": component_nominal_value(params, rx_ohm, component),
                "analytical_sensitivity": analytical_value,
                "numerical_sensitivity": numerical_value,
                "tolerance_pct": tol_pct,
                "estimated_abs_frequency_error_pct": abs(analytical_value) * tol_pct,
            }
        )
    return rows


def maybe_write_sensitivity_plot(path: Path, rows: list[dict[str, float]]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    labels = [str(row["component"]) for row in rows]
    analytical = [float(row["analytical_sensitivity"]) for row in rows]
    numerical = [float(row["numerical_sensitivity"]) for row in rows]

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    positions = list(range(len(labels)))
    width = 0.35
    axis.bar([value - width / 2.0 for value in positions], analytical, width=width, label="Analytical")
    axis.bar([value + width / 2.0 for value in positions], numerical, width=width, label="Numerical")
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Sensitivity coefficient")
    axis.set_title("Sensitivity of frequency to parameters")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def monte_carlo_tolerance_analysis(
    params: OscillatorParams,
    nominal_rx_ohm: float,
    tolerance_params: ToleranceParams,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    generator = random.Random(tolerance_params.random_seed)
    nominal_frequency = params.frequency_hz(nominal_rx_ohm)
    sample_rows: list[dict[str, float]] = []

    for sample_index in range(tolerance_params.monte_carlo_samples):
        r1_value = params.r1_ohm * (1.0 + generator.uniform(-tolerance_params.resistor_pct, tolerance_params.resistor_pct) / 100.0)
        r2_value = params.r2_ohm * (1.0 + generator.uniform(-tolerance_params.resistor_pct, tolerance_params.resistor_pct) / 100.0)
        r3_value = params.r3_ohm * (1.0 + generator.uniform(-tolerance_params.resistor_pct, tolerance_params.resistor_pct) / 100.0)
        c_value = params.c_f * (1.0 + generator.uniform(-tolerance_params.capacitor_pct, tolerance_params.capacitor_pct) / 100.0)
        rx_value = nominal_rx_ohm * (1.0 + generator.uniform(-tolerance_params.rx_pct, tolerance_params.rx_pct) / 100.0)

        sampled_params = replace(
            params,
            r1_ohm=r1_value,
            r2_ohm=r2_value,
            r3_ohm=r3_value,
            c_f=c_value,
        )
        frequency_hz = sampled_params.frequency_hz(rx_value)
        sample_rows.append(
            {
                "sample_index": float(sample_index),
                "r1_ohm": r1_value,
                "r2_ohm": r2_value,
                "r3_ohm": r3_value,
                "c_f": c_value,
                "rx_ohm": rx_value,
                "frequency_hz": frequency_hz,
                "frequency_error_pct": (frequency_hz - nominal_frequency) / nominal_frequency * 100.0,
            }
        )

    sorted_frequency = sorted(row["frequency_hz"] for row in sample_rows)
    sorted_error = sorted(row["frequency_error_pct"] for row in sample_rows)
    mean_frequency = sum(sorted_frequency) / len(sorted_frequency)
    mean_error = sum(sorted_error) / len(sorted_error)
    std_frequency = math.sqrt(sum((value - mean_frequency) ** 2 for value in sorted_frequency) / len(sorted_frequency))
    std_error = math.sqrt(sum((value - mean_error) ** 2 for value in sorted_error) / len(sorted_error))

    summary = {
        "nominal_rx_ohm": nominal_rx_ohm,
        "nominal_frequency_hz": nominal_frequency,
        "samples": float(len(sample_rows)),
        "mean_frequency_hz": mean_frequency,
        "std_frequency_hz": std_frequency,
        "min_frequency_hz": sorted_frequency[0],
        "max_frequency_hz": sorted_frequency[-1],
        "p05_frequency_hz": percentile(sorted_frequency, 0.05),
        "p95_frequency_hz": percentile(sorted_frequency, 0.95),
        "mean_error_pct": mean_error,
        "std_error_pct": std_error,
        "min_error_pct": sorted_error[0],
        "max_error_pct": sorted_error[-1],
        "p05_error_pct": percentile(sorted_error, 0.05),
        "p95_error_pct": percentile(sorted_error, 0.95),
    }
    return sample_rows, summary


def maybe_write_tolerance_histogram(path: Path, sample_rows: list[dict[str, float]]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    errors = [row["frequency_error_pct"] for row in sample_rows]
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.hist(errors, bins=40, color="#1f77b4", alpha=0.85, edgecolor="white")
    axis.set_title("Monte Carlo distribution of frequency error")
    axis.set_xlabel("Frequency error, %")
    axis.set_ylabel("Count")
    axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_tolerance_report(
    path: Path,
    params: OscillatorParams,
    nominal_rx_ohm: float,
    tolerance_params: ToleranceParams,
    sensitivity_rows: list[dict[str, float]],
    monte_carlo_summary: dict[str, float],
) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("Tolerance and sensitivity analysis\n")
        file.write("================================\n\n")
        file.write(
            f"Nominal point: Rx = {nominal_rx_ohm:.6g} ohm, f = {params.frequency_hz(nominal_rx_ohm):.6g} Hz\n"
        )
        file.write(
            f"Tolerances: R1/R2/R3 = +/-{tolerance_params.resistor_pct:.6g} %, "
            f"C = +/-{tolerance_params.capacitor_pct:.6g} %, "
            f"Rx = +/-{tolerance_params.rx_pct:.6g} %\n\n"
        )
        file.write("Sensitivity coefficients S_f^x = (df/f) / (dx/x):\n")
        for row in sensitivity_rows:
            file.write(
                f"{row['component']}: analytical = {row['analytical_sensitivity']:.6g}, "
                f"numerical = {row['numerical_sensitivity']:.6g}, "
                f"estimated |df/f| = {row['estimated_abs_frequency_error_pct']:.6g} %\n"
            )
        linearized_worst_case = sum(row["estimated_abs_frequency_error_pct"] for row in sensitivity_rows)
        file.write(f"\nLinearized worst-case sum of contributions = {linearized_worst_case:.6g} %\n\n")
        file.write("Monte Carlo summary:\n")
        file.write(f"Samples = {monte_carlo_summary['samples']:.0f}\n")
        file.write(f"Mean frequency = {monte_carlo_summary['mean_frequency_hz']:.6g} Hz\n")
        file.write(f"Std frequency = {monte_carlo_summary['std_frequency_hz']:.6g} Hz\n")
        file.write(
            f"5...95 percentile frequency = {monte_carlo_summary['p05_frequency_hz']:.6g} ..."
            f" {monte_carlo_summary['p95_frequency_hz']:.6g} Hz\n"
        )
        file.write(
            f"Error band 5...95 % = {monte_carlo_summary['p05_error_pct']:.6g} ..."
            f" {monte_carlo_summary['p95_error_pct']:.6g} %\n"
        )


def simulate_nonideal_frequency(
    params: OscillatorParams,
    rx_ohm: float,
    nonideal: NonIdealParams,
    r3_override_ohm: float | None = None,
) -> dict[str, float]:
    local_params = params if r3_override_ohm is None else replace(params, r3_ohm=r3_override_ohm)
    da2_limit = min(abs(params.u_sat_v), abs(nonideal.da2_output_limit_v))
    if da2_limit <= 0 or nonideal.da1_output_limit_v <= 0:
        return {"oscillates": 0.0, "frequency_hz": math.nan, "period_s": math.nan}

    alpha = local_params.alpha
    beta = local_params.beta
    effective_capacitance = max(local_params.c_f + nonideal.cell_parasitic_cap_f, local_params.c_f * 1e-6)
    effective_rx = max(rx_ohm + nonideal.capacitor_esr_ohm, rx_ohm * 1e-6)

    threshold_v = beta * da2_limit + nonideal.da2_input_offset_v
    effective_u1_v = alpha * da2_limit + nonideal.da1_input_offset_v - nonideal.da1_input_bias_a * effective_rx
    if threshold_v <= 0 or effective_u1_v <= 0:
        return {"oscillates": 0.0, "frequency_hz": math.nan, "period_s": math.nan}

    if nonideal.da1_output_limit_v <= threshold_v:
        return {"oscillates": 0.0, "frequency_hz": math.nan, "period_s": math.nan}

    slope_v_per_s = effective_u1_v / (effective_rx * effective_capacitance)
    if slope_v_per_s <= 0:
        return {"oscillates": 0.0, "frequency_hz": math.nan, "period_s": math.nan}

    if nonideal.da1_slew_rate_v_per_s > 0:
        slope_v_per_s = min(slope_v_per_s, nonideal.da1_slew_rate_v_per_s)

    half_period_s = 2.0 * threshold_v / slope_v_per_s
    transition_delay_s = 0.0
    if nonideal.da1_unity_gain_hz > 0:
        transition_delay_s += 1.0 / (2.0 * math.pi * nonideal.da1_unity_gain_hz)
    if nonideal.da2_bandwidth_hz > 0:
        transition_delay_s += 1.0 / (2.0 * math.pi * nonideal.da2_bandwidth_hz)
    if nonideal.da2_slew_rate_v_per_s > 0:
        transition_delay_s += 2.0 * da2_limit / nonideal.da2_slew_rate_v_per_s

    period_s = 2.0 * (half_period_s + transition_delay_s)
    if period_s <= 0:
        return {"oscillates": 0.0, "frequency_hz": math.nan, "period_s": math.nan}
    return {"oscillates": 1.0, "frequency_hz": 1.0 / period_s, "period_s": period_s}


def default_nonideal_cases(params: OscillatorParams) -> list[NonIdealCase]:
    return [
        NonIdealCase(
            name="near_ideal",
            title="Near-ideal approximate model",
            params=NonIdealParams(
                da1_unity_gain_hz=1e6,
                da2_bandwidth_hz=1e6,
                da1_slew_rate_v_per_s=1e7,
                da2_slew_rate_v_per_s=1e7,
                da1_output_limit_v=10.0,
                da2_output_limit_v=params.u_sat_v,
            ),
        ),
        NonIdealCase(
            name="finite_slew",
            title="Finite slew rate",
            params=NonIdealParams(
                da1_unity_gain_hz=1e6,
                da2_bandwidth_hz=1e6,
                da1_slew_rate_v_per_s=2_500.0,
                da2_slew_rate_v_per_s=30_000.0,
                da1_output_limit_v=10.0,
                da2_output_limit_v=params.u_sat_v,
            ),
        ),
        NonIdealCase(
            name="finite_bandwidth",
            title="Finite bandwidth",
            params=NonIdealParams(
                da1_unity_gain_hz=1_500.0,
                da2_bandwidth_hz=3_000.0,
                da1_slew_rate_v_per_s=1e7,
                da2_slew_rate_v_per_s=1e7,
                da1_output_limit_v=10.0,
                da2_output_limit_v=params.u_sat_v,
            ),
        ),
        NonIdealCase(
            name="offset_and_bias",
            title="Input offset and bias currents",
            params=NonIdealParams(
                da1_unity_gain_hz=1e6,
                da2_bandwidth_hz=1e6,
                da1_slew_rate_v_per_s=1e7,
                da2_slew_rate_v_per_s=1e7,
                da1_output_limit_v=10.0,
                da2_output_limit_v=params.u_sat_v,
                da1_input_offset_v=0.01,
                da2_input_offset_v=0.01,
                da1_input_bias_a=200e-9,
            ),
        ),
        NonIdealCase(
            name="capacitor_esr",
            title="Capacitor ESR approximation",
            params=NonIdealParams(
                da1_unity_gain_hz=1e6,
                da2_bandwidth_hz=1e6,
                da1_slew_rate_v_per_s=1e7,
                da2_slew_rate_v_per_s=1e7,
                da1_output_limit_v=10.0,
                da2_output_limit_v=params.u_sat_v,
                capacitor_esr_ohm=200.0,
            ),
        ),
        NonIdealCase(
            name="cell_parasitic_cap",
            title="Parasitic cell capacitance",
            params=NonIdealParams(
                da1_unity_gain_hz=1e6,
                da2_bandwidth_hz=1e6,
                da1_slew_rate_v_per_s=1e7,
                da2_slew_rate_v_per_s=1e7,
                da1_output_limit_v=10.0,
                da2_output_limit_v=params.u_sat_v,
                cell_parasitic_cap_f=0.3e-6,
            ),
        ),
        NonIdealCase(
            name="output_limit",
            title="Insufficient DA1 output swing",
            params=NonIdealParams(
                da1_unity_gain_hz=1e6,
                da2_bandwidth_hz=1e6,
                da1_slew_rate_v_per_s=1e7,
                da2_slew_rate_v_per_s=1e7,
                da1_output_limit_v=3.0,
                da2_output_limit_v=params.u_sat_v,
            ),
        ),
    ]


def run_r3_sweep(
    params: OscillatorParams,
    rx_ohm: float,
    r3_values: list[float],
    simulation_case: NonIdealCase,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    nominal_frequency = params.frequency_hz(rx_ohm)
    for r3_ohm in r3_values:
        local_params = replace(params, r3_ohm=r3_ohm)
        simulated = simulate_nonideal_frequency(local_params, rx_ohm, simulation_case.params)
        simulated_frequency = simulated["frequency_hz"]
        rows.append(
            {
                "r3_ohm": r3_ohm,
                "r3_kohm": r3_ohm / 1_000.0,
                "alpha": local_params.alpha,
                "beta": local_params.beta,
                "ideal_frequency_hz": local_params.frequency_hz(rx_ohm),
                "simulated_frequency_hz": simulated_frequency,
                "simulated_oscillates": simulated["oscillates"],
                "relative_deviation_pct": (
                    math.nan if math.isnan(simulated_frequency) else (simulated_frequency - nominal_frequency) / nominal_frequency * 100.0
                ),
                "u1_amplitude_v": local_params.alpha * params.u_sat_v,
                "u2_threshold_v": local_params.beta * params.u_sat_v,
            }
        )
    return rows


def maybe_write_r3_plot(path: Path, rows: list[dict[str, float]]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    r3_kohm = [row["r3_kohm"] for row in rows]
    ideal_frequency = [row["ideal_frequency_hz"] for row in rows]
    simulated_frequency = [row["simulated_frequency_hz"] for row in rows]

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.semilogx(r3_kohm, ideal_frequency, marker="o", linewidth=2.0, label="Ideal formula")
    axis.semilogx(r3_kohm, simulated_frequency, marker="s", linewidth=1.5, label="Dynamic simulation")
    axis.set_title("Frequency versus R3")
    axis.set_xlabel("R3, kOhm")
    axis.set_ylabel("Frequency, Hz")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_r3_report(path: Path, params: OscillatorParams, rx_ohm: float, rows: list[dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("R3 invariance study\n")
        file.write("===================\n\n")
        file.write(f"Reference Rx = {rx_ohm:.6g} ohm\n")
        file.write("Ideal formula predicts no dependence of frequency on R3.\n\n")
        for row in rows:
            simulated_text = "no oscillation" if math.isnan(row["simulated_frequency_hz"]) else f"{row['simulated_frequency_hz']:.6g} Hz"
            deviation_text = "n/a" if math.isnan(row["relative_deviation_pct"]) else f"{row['relative_deviation_pct']:.6g} %"
            file.write(
                f"R3 = {row['r3_ohm']:.6g} ohm, alpha = {row['alpha']:.6g}, beta = {row['beta']:.6g}, "
                f"f_ideal = {row['ideal_frequency_hz']:.6g} Hz, f_sim = {simulated_text}, deviation = {deviation_text}\n"
            )


def run_nonideal_comparison(
    params: OscillatorParams,
    rx_values: list[float],
    cases: list[NonIdealCase],
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    point_rows: list[dict[str, float]] = []
    summary_rows: list[dict[str, float]] = []

    for case in cases:
        case_errors: list[float] = []
        oscillating_points = 0
        for rx_ohm in rx_values:
            ideal_frequency_hz = params.frequency_hz(rx_ohm)
            simulated = simulate_nonideal_frequency(params, rx_ohm, case.params)
            simulated_frequency_hz = simulated["frequency_hz"]
            relative_error_pct = (
                math.nan
                if math.isnan(simulated_frequency_hz)
                else (simulated_frequency_hz - ideal_frequency_hz) / ideal_frequency_hz * 100.0
            )
            if not math.isnan(relative_error_pct):
                case_errors.append(relative_error_pct)
                oscillating_points += 1
            point_rows.append(
                {
                    "case_name": case.name,
                    "rx_ohm": rx_ohm,
                    "rx_kohm": rx_ohm / 1_000.0,
                    "ideal_frequency_hz": ideal_frequency_hz,
                    "simulated_frequency_hz": simulated_frequency_hz,
                    "relative_error_pct": relative_error_pct,
                    "oscillates": simulated["oscillates"],
                }
            )

        summary_rows.append(
            {
                "case_name": case.name,
                "oscillating_points": float(oscillating_points),
                "total_points": float(len(rx_values)),
                "mean_relative_error_pct": (
                    math.nan if not case_errors else sum(case_errors) / len(case_errors)
                ),
                "max_abs_relative_error_pct": (
                    math.nan if not case_errors else max(abs(value) for value in case_errors)
                ),
            }
        )
    return point_rows, summary_rows


def maybe_write_nonideal_plot(path: Path, point_rows: list[dict[str, float]], cases: list[NonIdealCase]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    for case in cases:
        case_rows = [row for row in point_rows if row["case_name"] == case.name and not math.isnan(row["relative_error_pct"])]
        if not case_rows:
            continue
        axis.plot(
            [row["rx_kohm"] for row in case_rows],
            [row["relative_error_pct"] for row in case_rows],
            marker="o",
            linewidth=1.8,
            label=case.name,
        )
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.set_title("Deviation of approximate nonideal model from ideal formula")
    axis.set_xlabel("Rx, kOhm")
    axis.set_ylabel("Relative frequency error, %")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_nonideal_report(
    path: Path,
    summary_rows: list[dict[str, float]],
) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("Approximate nonideal model comparison\n")
        file.write("===================================\n\n")
        for row in summary_rows:
            oscillation_text = f"{int(row['oscillating_points'])}/{int(row['total_points'])}"
            mean_error_text = "n/a" if math.isnan(row["mean_relative_error_pct"]) else f"{row['mean_relative_error_pct']:.6g} %"
            max_error_text = "n/a" if math.isnan(row["max_abs_relative_error_pct"]) else f"{row['max_abs_relative_error_pct']:.6g} %"
            file.write(
                f"{row['case_name']}: oscillation points = {oscillation_text}, "
                f"mean error = {mean_error_text}, max |error| = {max_error_text}\n"
            )


def linear_fit(x_values: list[float], y_values: list[float]) -> dict[str, float]:
    if len(x_values) != len(y_values):
        raise ValueError("x and y arrays must have the same length.")
    if len(x_values) < 2:
        raise ValueError("At least two points are required for linear fit.")

    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(y_values) / len(y_values)
    sxx = sum((x_value - x_mean) ** 2 for x_value in x_values)
    if sxx == 0:
        raise ValueError("Cannot fit a line when all x values are equal.")
    sxy = sum((x_value - x_mean) * (y_value - y_mean) for x_value, y_value in zip(x_values, y_values))

    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    predicted = [slope * x_value + intercept for x_value in x_values]
    ss_res = sum((y_value - y_hat) ** 2 for y_value, y_hat in zip(y_values, predicted))
    ss_tot = sum((y_value - y_mean) ** 2 for y_value in y_values)
    r_squared = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    max_abs_error = max(abs(y_value - y_hat) for y_value, y_hat in zip(y_values, predicted))

    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "max_abs_error": max_abs_error,
    }


def proportional_fit(x_values: list[float], y_values: list[float]) -> dict[str, float]:
    if len(x_values) != len(y_values):
        raise ValueError("x and y arrays must have the same length.")
    if len(x_values) < 2:
        raise ValueError("At least two points are required for proportional fit.")

    denominator = sum(x_value * x_value for x_value in x_values)
    if denominator == 0:
        raise ValueError("Cannot fit a proportional model when all x values are zero.")
    slope = sum(x_value * y_value for x_value, y_value in zip(x_values, y_values)) / denominator
    predicted = [slope * x_value for x_value in x_values]
    ss_res = sum((y_value - y_hat) ** 2 for y_value, y_hat in zip(y_values, predicted))
    ss_zero = sum(y_value * y_value for y_value in y_values)
    r_squared_zero = 1.0 if ss_zero == 0 else 1.0 - ss_res / ss_zero
    abs_errors = [abs(y_value - y_hat) for y_value, y_hat in zip(y_values, predicted)]
    rel_errors_pct = [
        0.0 if y_value == 0 else abs((y_hat - y_value) / y_value) * 100.0
        for y_value, y_hat in zip(y_values, predicted)
    ]

    return {
        "slope": slope,
        "intercept": 0.0,
        "r_squared_zero": r_squared_zero,
        "max_abs_error": max(abs_errors),
        "max_rel_error_pct": max(rel_errors_pct),
    }


def enrich_summary_rows(
    params: OscillatorParams,
    summary_rows: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    summary_rows.sort(key=lambda row: row["rx_ohm"])

    frequency_values = [row["frequency_hz"] for row in summary_rows]
    conductance_values = [row["gx_siemens"] for row in summary_rows]
    linear_metrics = linear_fit(frequency_values, conductance_values)
    proportional_metrics = proportional_fit(frequency_values, conductance_values)
    expected_slope = 4.0 * (params.r1_ohm + params.r2_ohm) * params.c_f / params.r1_ohm

    max_frequency = max(frequency_values)
    max_conductance = max(conductance_values)

    for row in summary_rows:
        gx_siemens = row["gx_siemens"]
        frequency_hz = row["frequency_hz"]

        gx_fit_linear = linear_metrics["slope"] * frequency_hz + linear_metrics["intercept"]
        gx_fit_proportional = proportional_metrics["slope"] * frequency_hz
        gx_norm = 0.0 if max_conductance == 0 else gx_siemens / max_conductance
        f_norm = 0.0 if max_frequency == 0 else frequency_hz / max_frequency

        row["rx_kohm"] = row["rx_ohm"] / 1_000.0
        row["gx_uS"] = gx_siemens * 1e6
        row["f_over_fmax"] = f_norm
        row["gx_over_gmax"] = gx_norm
        row["norm_difference"] = f_norm - gx_norm
        row["gx_fit_linear_siemens"] = gx_fit_linear
        row["gx_fit_linear_uS"] = gx_fit_linear * 1e6
        row["gx_fit_linear_error_uS"] = (gx_fit_linear - gx_siemens) * 1e6
        row["gx_fit_proportional_siemens"] = gx_fit_proportional
        row["gx_fit_proportional_uS"] = gx_fit_proportional * 1e6
        row["gx_fit_proportional_error_uS"] = (gx_fit_proportional - gx_siemens) * 1e6
        row["gx_fit_proportional_error_pct"] = (
            0.0 if gx_siemens == 0 else (gx_fit_proportional - gx_siemens) / gx_siemens * 100.0
        )
        row["expected_gx_from_frequency_siemens"] = expected_slope * frequency_hz
        row["expected_gx_error_uS"] = (expected_slope * frequency_hz - gx_siemens) * 1e6

    linear_metrics["expected_slope"] = expected_slope
    proportional_metrics["expected_slope"] = expected_slope
    proportional_metrics["slope_error_pct"] = (
        0.0 if expected_slope == 0 else (proportional_metrics["slope"] - expected_slope) / expected_slope * 100.0
    )
    return linear_metrics, proportional_metrics


def maybe_write_plot(path: Path, rows: list[dict[str, float | int]], title: str) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    time_s = [float(row["time_s"]) for row in rows]
    u1_v = [float(row["u1_v"]) for row in rows]
    u2_v = [float(row["u2_v"]) for row in rows]
    uout_v = [float(row["uout_v"]) for row in rows]
    period_s = time_s[-1] / max(float(rows[-1]["half_cycle"] + 1) / 2.0, 1.0)
    frequency_hz = 0.0 if period_s <= 0 else 1.0 / period_s
    u1_amplitude_v = max(abs(value) for value in u1_v)
    u2_amplitude_v = max(abs(value) for value in u2_v)
    uout_amplitude_v = max(abs(value) for value in uout_v)

    figure, axis = plt.subplots(figsize=(10, 4.8))
    axis.plot(time_s, u1_v, label="U1", linewidth=2.0, color="#1f77b4")
    axis.plot(time_s, u2_v, label="U2", linewidth=2.0, color="#d62728")
    axis.set_title(title)
    axis.set_xlabel("Time, s")
    axis.set_ylabel("Voltage, V")
    axis.grid(True, alpha=0.3)
    axis.legend()
    info_text = (
        f"f = {frequency_hz:.3f} Hz\n"
        f"T = {period_s:.5f} s\n"
        f"|Urect| = {uout_amplitude_v:.3f} V\n"
        f"|Utri| = {u2_amplitude_v:.3f} V\n"
        f"|U1| = {u1_amplitude_v:.3f} V"
    )
    axis.text(
        0.02,
        0.98,
        info_text,
        transform=axis.transAxes,
        va="top",
        ha="left",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9, "edgecolor": "#888888"},
        fontsize=9,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def maybe_write_linearity_plot(
    path: Path,
    summary_rows: list[dict[str, float]],
    linear_metrics: dict[str, float],
    proportional_metrics: dict[str, float],
) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    rows_by_frequency = sorted(summary_rows, key=lambda row: row["frequency_hz"])
    frequency_hz = [row["frequency_hz"] for row in rows_by_frequency]
    conductance_uS = [row["gx_uS"] for row in rows_by_frequency]
    conductance_fit_linear_uS = [row["gx_fit_linear_uS"] for row in rows_by_frequency]
    conductance_fit_proportional_uS = [row["gx_fit_proportional_uS"] for row in rows_by_frequency]
    f_norm = [row["f_over_fmax"] for row in rows_by_frequency]
    gx_norm = [row["gx_over_gmax"] for row in rows_by_frequency]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(frequency_hz, conductance_uS, "o", label="Model points", color="#1f77b4")
    axes[0].plot(
        frequency_hz,
        conductance_fit_proportional_uS,
        label="Fit through origin",
        linewidth=2.0,
        color="#d62728",
    )
    axes[0].plot(
        frequency_hz,
        conductance_fit_linear_uS,
        label="General linear fit",
        linewidth=1.5,
        color="#2ca02c",
        linestyle="--",
    )
    axes[0].set_title("Conductance vs frequency")
    axes[0].set_xlabel("f, Hz")
    axes[0].set_ylabel("Gx, uS")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(f_norm, gx_norm, "o", color="#1f77b4", label="Normalized points")
    axes[1].plot([0.0, 1.0], [0.0, 1.0], linewidth=2.0, color="#d62728", label="Ideal y = x")
    axes[1].set_title("Normalized proportionality")
    axes[1].set_xlabel("f / f_max")
    axes[1].set_ylabel("Gx / G_max")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    figure.suptitle(
        "Linearity of Gx(f): "
        f"R^2 = {linear_metrics['r_squared']:.6f}, "
        f"R0^2 = {proportional_metrics['r_squared_zero']:.6f}"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_linearity_report(
    path: Path,
    params: OscillatorParams,
    summary_rows: list[dict[str, float]],
    linear_metrics: dict[str, float],
    proportional_metrics: dict[str, float],
) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("Conductometric oscillator linearity report\n")
        file.write("=========================================\n\n")
        file.write(
            f"R1 = {params.r1_ohm:.6g} ohm, R2 = {params.r2_ohm:.6g} ohm, "
            f"R3 = {params.r3_ohm:.6g} ohm, C = {params.c_f:.6g} F\n\n"
        )
        file.write("Theoretical proportional law:\n")
        file.write("Gx = k * f\n")
        file.write(
            f"k_theoretical = 4 * (R1 + R2) * C / R1 = {linear_metrics['expected_slope']:.12g} S/Hz\n\n"
        )
        file.write("General linear fit:\n")
        file.write(
            f"Gx = {linear_metrics['slope']:.12g} * f + {linear_metrics['intercept']:.12g}\n"
        )
        file.write(f"R^2 = {linear_metrics['r_squared']:.12g}\n")
        file.write(f"Max absolute fit error = {linear_metrics['max_abs_error'] * 1e6:.12g} uS\n\n")
        file.write("Proportional fit through origin:\n")
        file.write(f"Gx = {proportional_metrics['slope']:.12g} * f\n")
        file.write(f"R0^2 = {proportional_metrics['r_squared_zero']:.12g}\n")
        file.write(f"Slope error vs theory = {proportional_metrics['slope_error_pct']:.12g} %\n")
        file.write(f"Max absolute fit error = {proportional_metrics['max_abs_error'] * 1e6:.12g} uS\n")
        file.write(f"Max relative fit error = {proportional_metrics['max_rel_error_pct']:.12g} %\n\n")
        file.write("Point table:\n")
        for row in summary_rows:
            file.write(
                f"Rx = {row['rx_ohm']:.6g} ohm ({row['rx_kohm']:.6g} kOhm), "
                f"Gx = {row['gx_uS']:.6g} uS, f = {row['frequency_hz']:.6g} Hz, "
                f"f/fmax = {row['f_over_fmax']:.6g}, Gx/Gmax = {row['gx_over_gmax']:.6g}, "
                f"prop_error = {row['gx_fit_proportional_error_pct']:.6g} %\n"
            )


def search_nominal_sets(
    fixed_capacitance_f: float,
    u_sat_v: float,
    rx_values: list[float],
) -> list[dict[str, float]]:
    candidate_r1 = [1_000.0, 1_500.0, 2_200.0, 3_300.0, 4_700.0, 6_800.0, 10_000.0, 15_000.0, 22_000.0]
    candidate_r2 = [3_300.0, 4_700.0, 6_800.0, 10_000.0, 15_000.0, 22_000.0, 33_000.0, 47_000.0, 68_000.0]
    candidate_r3 = [1_000.0, 2_200.0, 3_300.0, 4_700.0, 6_800.0, 10_000.0, 15_000.0, 22_000.0, 33_000.0]

    rx_min_ohm = min(rx_values)
    rx_max_ohm = max(rx_values)
    rows: list[dict[str, float]] = []

    for r1_ohm in candidate_r1:
        for r2_ohm in candidate_r2:
            if r2_ohm <= r1_ohm:
                continue
            params_without_r3 = OscillatorParams(
                r1_ohm=r1_ohm,
                r2_ohm=r2_ohm,
                r3_ohm=10_000.0,
                c_f=fixed_capacitance_f,
                u_sat_v=u_sat_v,
            )
            f_max_hz = params_without_r3.frequency_hz(rx_min_ohm)
            f_min_hz = params_without_r3.frequency_hz(rx_max_ohm)
            if not (20.0 <= f_min_hz <= 600.0 and 100.0 <= f_max_hz <= 5_000.0):
                continue

            for r3_ohm in candidate_r3:
                params = replace(params_without_r3, r3_ohm=r3_ohm)
                u1_amplitude_v = params.alpha * u_sat_v
                u2_amplitude_v = params.beta * u_sat_v
                total_feedback_ohm = params.total_feedback_ohm
                bias_current_ua = u_sat_v / total_feedback_ohm * 1e6

                if not (0.35 <= u1_amplitude_v <= 1.8):
                    continue
                if not (1.2 <= u2_amplitude_v <= 4.2):
                    continue
                if not (60.0 <= bias_current_ua <= 1_200.0):
                    continue

                level_score = abs(u1_amplitude_v - 0.8) / 0.8 + abs(u2_amplitude_v - 2.6) / 2.6
                frequency_score = abs(f_min_hz - 80.0) / 80.0 + abs(f_max_hz - 600.0) / 600.0
                current_score = abs(bias_current_ua - 250.0) / 250.0
                simplicity_penalty = 0.0 if r1_ohm in (2_200.0, 3_300.0, 4_700.0, 6_800.0, 10_000.0) else 0.08
                u1_bonus = 0.25 / max(u1_amplitude_v, 1e-6)

                rows.append(
                    {
                        "r1_ohm": r1_ohm,
                        "r2_ohm": r2_ohm,
                        "r3_ohm": r3_ohm,
                        "c_f": fixed_capacitance_f,
                        "alpha": params.alpha,
                        "beta": params.beta,
                        "u1_amplitude_v": u1_amplitude_v,
                        "u2_amplitude_v": u2_amplitude_v,
                        "frequency_min_hz": f_min_hz,
                        "frequency_max_hz": f_max_hz,
                        "frequency_span_ratio": f_max_hz / f_min_hz,
                        "feedback_chain_current_uA": bias_current_ua,
                        "score": level_score + frequency_score + current_score + simplicity_penalty + u1_bonus,
                    }
                )

    rows.sort(key=lambda row: (row["score"], row["r1_ohm"], row["r2_ohm"], row["r3_ohm"]))
    return rows


def write_nominal_search_report(
    path: Path,
    rows: list[dict[str, float]],
    fixed_capacitance_f: float,
    rx_values: list[float],
) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("Nominal value search for fixed C\n")
        file.write("================================\n\n")
        file.write(
            f"Fixed capacitor: C = {fixed_capacitance_f:.6g} F. "
            f"Evaluated over Rx = {min(rx_values):.6g} ... {max(rx_values):.6g} ohm.\n\n"
        )
        file.write(
            "Selection criteria: moderate feedback current, practical signal levels, "
            "and a frequency range suitable for measurement.\n\n"
        )
        for index, row in enumerate(rows[:10], start=1):
            file.write(
                f"{index}. R1 = {row['r1_ohm']:.6g} ohm, R2 = {row['r2_ohm']:.6g} ohm, "
                f"R3 = {row['r3_ohm']:.6g} ohm: "
                f"f = {row['frequency_min_hz']:.6g} ... {row['frequency_max_hz']:.6g} Hz, "
                f"U1 = {row['u1_amplitude_v']:.6g} V, U2 threshold = {row['u2_amplitude_v']:.6g} V, "
                f"I_chain = {row['feedback_chain_current_uA']:.6g} uA\n"
            )


def maybe_write_nominal_search_plot(path: Path, rows: list[dict[str, float]]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    top_rows = rows[:12]
    labels = [f"R1={row['r1_ohm']:.0f}\nR2={row['r2_ohm']:.0f}\nR3={row['r3_ohm']:.0f}" for row in top_rows]
    f_min = [row["frequency_min_hz"] for row in top_rows]
    f_max = [row["frequency_max_hz"] for row in top_rows]
    u1 = [row["u1_amplitude_v"] for row in top_rows]
    u2 = [row["u2_amplitude_v"] for row in top_rows]

    figure, axes = plt.subplots(2, 1, figsize=(11, 7.5))
    positions = list(range(len(top_rows)))

    axes[0].bar(positions, f_max, color="#1f77b4", alpha=0.85, label="f at Rx min")
    axes[0].bar(positions, f_min, color="#ff7f0e", alpha=0.85, label="f at Rx max")
    axes[0].set_ylabel("Frequency, Hz")
    axes[0].set_title("Top nominal sets: frequency range")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].plot(positions, u1, marker="o", linewidth=1.8, label="U1 amplitude")
    axes[1].plot(positions, u2, marker="s", linewidth=1.8, label="U2 threshold")
    axes[1].set_ylabel("Voltage, V")
    axes[1].set_title("Top nominal sets: signal levels")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend()
    axes[1].set_xticks(positions, labels, rotation=0)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def run_parasitic_capacitance_study(
    params: OscillatorParams,
    rx_values: list[float],
    parasitic_caps_f: list[float],
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    base_case = NonIdealParams(
        da1_unity_gain_hz=1e6,
        da2_bandwidth_hz=1e6,
        da1_slew_rate_v_per_s=1e7,
        da2_slew_rate_v_per_s=1e7,
        da1_output_limit_v=10.0,
        da2_output_limit_v=params.u_sat_v,
    )
    for parasitic_cap_f in parasitic_caps_f:
        nonideal = replace(base_case, cell_parasitic_cap_f=parasitic_cap_f)
        for rx_ohm in rx_values:
            ideal_frequency_hz = params.frequency_hz(rx_ohm)
            simulated = simulate_nonideal_frequency(params, rx_ohm, nonideal)
            rows.append(
                {
                    "parasitic_cap_f": parasitic_cap_f,
                    "parasitic_cap_nF": parasitic_cap_f * 1e9,
                    "rx_ohm": rx_ohm,
                    "rx_kohm": rx_ohm / 1e3,
                    "ideal_frequency_hz": ideal_frequency_hz,
                    "simulated_frequency_hz": simulated["frequency_hz"],
                    "relative_error_pct": (
                        math.nan
                        if math.isnan(simulated["frequency_hz"])
                        else (simulated["frequency_hz"] - ideal_frequency_hz) / ideal_frequency_hz * 100.0
                    ),
                }
            )
    return rows


def maybe_write_parasitic_capacitance_plot(path: Path, rows: list[dict[str, float]]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    figure, axis = plt.subplots(figsize=(9.5, 5.0))
    cap_values_nF = sorted({row["parasitic_cap_nF"] for row in rows})
    for cap_nF in cap_values_nF:
        case_rows = [row for row in rows if row["parasitic_cap_nF"] == cap_nF]
        axis.plot(
            [row["rx_kohm"] for row in case_rows],
            [row["relative_error_pct"] for row in case_rows],
            marker="o",
            linewidth=1.8,
            label=f"Cpar = {cap_nF:.0f} nF",
        )
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.set_title("Influence of parasitic sensor capacitance")
    axis.set_xlabel("Rx, kOhm")
    axis.set_ylabel("Frequency deviation, %")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_parasitic_capacitance_report(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("Parasitic capacitance study\n")
        file.write("==========================\n\n")
        for cap_nF in sorted({row["parasitic_cap_nF"] for row in rows}):
            case_rows = [row for row in rows if row["parasitic_cap_nF"] == cap_nF]
            max_abs_error = max(abs(row["relative_error_pct"]) for row in case_rows)
            file.write(f"Cpar = {cap_nF:.6g} nF: max |error| = {max_abs_error:.6g} %\n")


def run_temperature_study(
    params: OscillatorParams,
    rx_reference_ohm: float,
    temperatures_c: list[float],
    reference_temp_c: float = 25.0,
    rx_tempco_per_c: float = -0.02,
    capacitance_tempco_per_c: float = 200e-6,
    resistor_tempco_per_c: float = 100e-6,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for temperature_c in temperatures_c:
        delta_t = temperature_c - reference_temp_c
        rx_ohm = max(rx_reference_ohm * (1.0 + rx_tempco_per_c * delta_t), rx_reference_ohm * 0.05)
        r1_ohm = max(params.r1_ohm * (1.0 + resistor_tempco_per_c * delta_t), params.r1_ohm * 0.5)
        r2_ohm = max(params.r2_ohm * (1.0 + resistor_tempco_per_c * delta_t), params.r2_ohm * 0.5)
        r3_ohm = max(params.r3_ohm * (1.0 + resistor_tempco_per_c * delta_t), params.r3_ohm * 0.5)
        c_f = max(params.c_f * (1.0 + capacitance_tempco_per_c * delta_t), params.c_f * 0.5)
        temp_params = OscillatorParams(r1_ohm=r1_ohm, r2_ohm=r2_ohm, r3_ohm=r3_ohm, c_f=c_f, u_sat_v=params.u_sat_v)
        frequency_hz = temp_params.frequency_hz(rx_ohm)
        rows.append(
            {
                "temperature_c": temperature_c,
                "rx_ohm": rx_ohm,
                "gx_uS": 1.0 / rx_ohm * 1e6,
                "r1_ohm": r1_ohm,
                "r2_ohm": r2_ohm,
                "r3_ohm": r3_ohm,
                "c_f": c_f,
                "frequency_hz": frequency_hz,
            }
        )

    reference_frequency_hz = next(row["frequency_hz"] for row in rows if row["temperature_c"] == reference_temp_c)
    for row in rows:
        row["frequency_shift_pct"] = (row["frequency_hz"] - reference_frequency_hz) / reference_frequency_hz * 100.0
    return rows


def maybe_write_temperature_plot(path: Path, rows: list[dict[str, float]]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    temperatures = [row["temperature_c"] for row in rows]
    frequency = [row["frequency_hz"] for row in rows]
    shift = [row["frequency_shift_pct"] for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(temperatures, frequency, marker="o", linewidth=2.0)
    axes[0].set_title("Frequency versus temperature")
    axes[0].set_xlabel("Temperature, °C")
    axes[0].set_ylabel("f, Hz")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(temperatures, shift, marker="s", linewidth=2.0, color="#d62728")
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("Relative frequency shift")
    axes[1].set_xlabel("Temperature, °C")
    axes[1].set_ylabel("Δf/f at 25°C, %")
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


def write_temperature_report(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write("Temperature study\n")
        file.write("=================\n\n")
        file.write("Assumptions: Rx tempco = -2 %/°C, capacitor tempco = 200 ppm/°C, resistor tempco = 100 ppm/°C.\n\n")
        for row in rows:
            file.write(
                f"T = {row['temperature_c']:.6g} °C: Rx = {row['rx_ohm']:.6g} ohm, "
                f"Gx = {row['gx_uS']:.6g} uS, f = {row['frequency_hz']:.6g} Hz, "
                f"shift = {row['frequency_shift_pct']:.6g} %\n"
            )


def print_header(params: OscillatorParams) -> None:
    print("Idealized conductometric oscillator model")
    print(f"R1 = {params.r1_ohm:.6g} ohm, R2 = {params.r2_ohm:.6g} ohm, R3 = {params.r3_ohm:.6g} ohm")
    print(f"C = {params.c_f:.6g} F, U_sat = +/-{params.u_sat_v:.6g} V")
    print()
    print(f"alpha = U3 / Uout = R1 / (R1 + R2 + R3) = {params.alpha:.6g}")
    print(f"beta  = U4 / Uout = (R1 + R2) / (R1 + R2 + R3) = {params.beta:.6g}")
    print("f = alpha / (4 * beta * Rx * C)")
    print("f = R1 / (4 * (R1 + R2) * Rx * C)")
    print("f = Gx * R1 / (4 * (R1 + R2) * C), where Gx = 1 / Rx")
    print()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    params = OscillatorParams(
        r1_ohm=args.r1,
        r2_ohm=args.r2,
        r3_ohm=args.r3,
        c_f=args.c,
        u_sat_v=args.usat,
    )
    tolerance_params = ToleranceParams(
        resistor_pct=args.tol_r_pct,
        capacitor_pct=args.tol_c_pct,
        rx_pct=args.tol_rx_pct,
        monte_carlo_samples=args.monte_carlo_samples,
        random_seed=args.monte_carlo_seed,
    )
    rx_values = resolve_rx_values(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_rx_ohm = representative_rx_value(rx_values)

    print_header(params)
    print(f"Rx points: {', '.join(f'{value:.6g}' for value in rx_values)}")
    print(f"Reference Rx for tolerance and R3 studies: {reference_rx_ohm:.6g} ohm")
    print()

    summary_rows: list[dict[str, float]] = []
    for rx_ohm in rx_values:
        case_name = sanitize_case_name(rx_ohm)
        case_dir = output_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)

        waveform_rows = simulate_case(
            params=params,
            rx_ohm=rx_ohm,
            cycles=args.cycles,
            samples_per_half=args.samples_per_half,
        )
        write_waveform_csv(case_dir / "waveforms.csv", waveform_rows)

        plot_written = False
        if not args.no_plots:
            plot_written = maybe_write_plot(
                case_dir / "waveforms.png",
                waveform_rows,
                title=f"Waveforms for Rx = {rx_ohm:.6g} ohm",
            )

        frequency_hz = params.frequency_hz(rx_ohm)
        period_s = params.period_s(rx_ohm)
        summary_rows.append(
            {
                "rx_ohm": rx_ohm,
                "gx_siemens": 1.0 / rx_ohm,
                "frequency_hz": frequency_hz,
                "period_s": period_s,
                "u1_amplitude_v": params.alpha * params.u_sat_v,
                "u2_amplitude_v": params.beta * params.u_sat_v,
            }
        )

        plot_note = "with PNG plot" if plot_written else "without plot"
        print(
            f"{case_name}: f = {frequency_hz:.6g} Hz, T = {period_s:.6g} s, "
            f"saved {plot_note} to {case_dir}"
        )

    linear_metrics, proportional_metrics = enrich_summary_rows(params, summary_rows)
    write_summary_csv(output_dir / "summary.csv", summary_rows)
    write_summary_csv(output_dir / "table_rx_gx_f.csv", summary_rows)
    write_linearity_report(
        output_dir / "linearity_report.txt",
        params,
        summary_rows,
        linear_metrics,
        proportional_metrics,
    )

    linearity_plot_written = False
    if not args.no_plots:
        linearity_plot_written = maybe_write_linearity_plot(
            output_dir / "gx_vs_frequency.png",
            summary_rows,
            linear_metrics,
            proportional_metrics,
        )

    sensitivity_rows = build_sensitivity_rows(params, reference_rx_ohm, tolerance_params)
    monte_carlo_rows, monte_carlo_summary = monte_carlo_tolerance_analysis(
        params,
        reference_rx_ohm,
        tolerance_params,
    )
    write_summary_csv(output_dir / "sensitivity_coefficients.csv", sensitivity_rows)
    write_summary_csv(output_dir / "tolerance_monte_carlo_samples.csv", monte_carlo_rows)
    write_summary_csv(output_dir / "tolerance_monte_carlo_summary.csv", [monte_carlo_summary])
    write_tolerance_report(
        output_dir / "tolerance_report.txt",
        params,
        reference_rx_ohm,
        tolerance_params,
        sensitivity_rows,
        monte_carlo_summary,
    )

    sensitivity_plot_written = False
    tolerance_histogram_written = False
    if not args.no_plots:
        sensitivity_plot_written = maybe_write_sensitivity_plot(
            output_dir / "sensitivity_coefficients.png",
            sensitivity_rows,
        )
        tolerance_histogram_written = maybe_write_tolerance_histogram(
            output_dir / "tolerance_monte_carlo_histogram.png",
            monte_carlo_rows,
        )

    nonideal_cases = default_nonideal_cases(params)
    r3_rows = run_r3_sweep(
        params,
        reference_rx_ohm,
        [1_000.0, 10_000.0, 100_000.0],
        nonideal_cases[0],
    )
    write_summary_csv(output_dir / "r3_sweep.csv", r3_rows)
    write_r3_report(output_dir / "r3_sweep_report.txt", params, reference_rx_ohm, r3_rows)

    r3_plot_written = False
    if not args.no_plots:
        r3_plot_written = maybe_write_r3_plot(output_dir / "r3_sweep.png", r3_rows)

    nonideal_point_rows, nonideal_summary_rows = run_nonideal_comparison(params, rx_values, nonideal_cases)
    write_summary_csv(output_dir / "nonideal_comparison_points.csv", nonideal_point_rows)
    write_summary_csv(output_dir / "nonideal_comparison_summary.csv", nonideal_summary_rows)
    write_nonideal_report(output_dir / "nonideal_comparison_report.txt", nonideal_summary_rows)

    nonideal_plot_written = False
    if not args.no_plots:
        nonideal_plot_written = maybe_write_nonideal_plot(
            output_dir / "nonideal_comparison.png",
            nonideal_point_rows,
            nonideal_cases,
        )

    nominal_search_rows = search_nominal_sets(params.c_f, params.u_sat_v, rx_values)
    write_summary_csv(output_dir / "nominal_search.csv", nominal_search_rows)
    write_nominal_search_report(
        output_dir / "nominal_search_report.txt",
        nominal_search_rows,
        params.c_f,
        rx_values,
    )

    nominal_search_plot_written = False
    if nominal_search_rows and not args.no_plots:
        nominal_search_plot_written = maybe_write_nominal_search_plot(
            output_dir / "nominal_search.png",
            nominal_search_rows,
        )

    parasitic_capacitance_rows = run_parasitic_capacitance_study(
        params,
        rx_values,
        [0.0, 50e-9, 100e-9, 220e-9, 330e-9],
    )
    write_summary_csv(output_dir / "parasitic_capacitance_study.csv", parasitic_capacitance_rows)
    write_parasitic_capacitance_report(
        output_dir / "parasitic_capacitance_report.txt",
        parasitic_capacitance_rows,
    )

    parasitic_capacitance_plot_written = False
    if not args.no_plots:
        parasitic_capacitance_plot_written = maybe_write_parasitic_capacitance_plot(
            output_dir / "parasitic_capacitance_study.png",
            parasitic_capacitance_rows,
        )

    temperature_rows = run_temperature_study(
        params,
        reference_rx_ohm,
        [-10.0, 0.0, 25.0, 50.0, 75.0],
    )
    write_summary_csv(output_dir / "temperature_study.csv", temperature_rows)
    write_temperature_report(output_dir / "temperature_report.txt", temperature_rows)

    temperature_plot_written = False
    if not args.no_plots:
        temperature_plot_written = maybe_write_temperature_plot(
            output_dir / "temperature_study.png",
            temperature_rows,
        )

    print()
    print(f"Summary saved to {output_dir / 'summary.csv'}")
    print(f"Table saved to {output_dir / 'table_rx_gx_f.csv'}")
    print(f"Linearity report saved to {output_dir / 'linearity_report.txt'}")
    if linearity_plot_written:
        print(f"Linearity plot saved to {output_dir / 'gx_vs_frequency.png'}")
    print(f"Sensitivity table saved to {output_dir / 'sensitivity_coefficients.csv'}")
    print(f"Tolerance report saved to {output_dir / 'tolerance_report.txt'}")
    print(f"R3 sweep saved to {output_dir / 'r3_sweep.csv'}")
    print(f"Nonideal comparison saved to {output_dir / 'nonideal_comparison_points.csv'}")
    print(f"Nominal search saved to {output_dir / 'nominal_search.csv'}")
    print(f"Parasitic capacitance study saved to {output_dir / 'parasitic_capacitance_study.csv'}")
    print(f"Temperature study saved to {output_dir / 'temperature_study.csv'}")
    if sensitivity_plot_written:
        print(f"Sensitivity plot saved to {output_dir / 'sensitivity_coefficients.png'}")
    if tolerance_histogram_written:
        print(f"Tolerance histogram saved to {output_dir / 'tolerance_monte_carlo_histogram.png'}")
    if r3_plot_written:
        print(f"R3 sweep plot saved to {output_dir / 'r3_sweep.png'}")
    if nonideal_plot_written:
        print(f"Nonideal comparison plot saved to {output_dir / 'nonideal_comparison.png'}")
    if nominal_search_plot_written:
        print(f"Nominal search plot saved to {output_dir / 'nominal_search.png'}")
    if parasitic_capacitance_plot_written:
        print(f"Parasitic capacitance plot saved to {output_dir / 'parasitic_capacitance_study.png'}")
    if temperature_plot_written:
        print(f"Temperature plot saved to {output_dir / 'temperature_study.png'}")
    print(
        "Linearity metrics: "
        f"R^2 = {linear_metrics['r_squared']:.6g}, "
        f"R0^2 = {proportional_metrics['r_squared_zero']:.6g}, "
        f"slope error = {proportional_metrics['slope_error_pct']:.6g}%"
    )
    print(
        "Tolerance Monte Carlo: "
        f"mean error = {monte_carlo_summary['mean_error_pct']:.6g}%, "
        f"std = {monte_carlo_summary['std_error_pct']:.6g}%, "
        f"5...95% = {monte_carlo_summary['p05_error_pct']:.6g}%..."
        f"{monte_carlo_summary['p95_error_pct']:.6g}%"
    )
    if nominal_search_rows:
        best_row = nominal_search_rows[0]
        print(
            "Suggested nominal set: "
            f"R1 = {best_row['r1_ohm']:.6g} ohm, "
            f"R2 = {best_row['r2_ohm']:.6g} ohm, "
            f"R3 = {best_row['r3_ohm']:.6g} ohm, "
            f"f = {best_row['frequency_min_hz']:.6g}...{best_row['frequency_max_hz']:.6g} Hz"
        )
    max_parasitic_error_pct = max(abs(row["relative_error_pct"]) for row in parasitic_capacitance_rows)
    max_temperature_shift_pct = max(abs(row["frequency_shift_pct"]) for row in temperature_rows)
    print(
        "Additional studies: "
        f"max |parasitic-cap error| = {max_parasitic_error_pct:.6g}%, "
        f"max |temperature shift| = {max_temperature_shift_pct:.6g}%"
    )


if __name__ == "__main__":
    main()
