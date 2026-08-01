# Conductometric Relaxation Oscillator — Design & Analysis

Simulation and design-analysis toolkit for a **frequency-output liquid
conductivity sensor** based on a relaxation (RC) oscillator. The output
frequency is a function of the solution conductivity, and this tool evaluates
how well that relationship holds under real-world conditions.

The command-line tool covers the full design workflow:

- **Frequency model** — output frequency as a function of the sensor
  resistance `Rx` (equivalently, conductance `Gx`) and the circuit components.
- **Linearity analysis** — least-squares and proportional fits of frequency vs.
  conductivity, with R² and full-scale nonlinearity.
- **Sensitivity coefficients** — analytical and numerical sensitivity of the
  output frequency to each component (R1, R2, R3, C, Rx).
- **Monte-Carlo tolerance analysis** — error distribution given component
  tolerances (resistors, capacitor, Rx instability).
- **Non-ideal op-amp effects** — finite slew rate, limited bandwidth, offset and
  bias, capacitor ESR, parasitic capacitance, output clamping.
- **Component selection** — search over nominal resistor sets for a target
  frequency range.
- **Environmental studies** — parasitic-capacitance and temperature drift.

All results are exported as CSV reports and PNG figures.

---

## Results

Output frequency vs. liquid conductivity — the response is highly linear across
the working range, which is the key property for a usable sensor:

![Linearity](assets/linearity.png)

Monte-Carlo tolerance analysis — distribution of the relative frequency error
given realistic component tolerances:

![Monte Carlo tolerance](assets/monte_carlo.png)

Effect of op-amp non-idealities on the output frequency, compared against the
ideal model:

![Non-ideal comparison](assets/nonideal_comparison.png)

Sensitivity of the output frequency to each circuit component:

![Sensitivity coefficients](assets/sensitivity.png)

---

## Getting started

```bash
pip install -r requirements.txt

# Run with a set of conductance values (siemens):
python oscillator_sensor.py \
    --gx 0.132e-3 0.264e-3 0.526e-3 0.792e-3 1.056e-3 1.320e-3 1.584e-3 1.848e-3 \
    --output-dir outputs
```

Or provide sensor resistances directly, or an automatically generated range:

```bash
# explicit Rx values (ohms)
python oscillator_sensor.py --rx 500 750 1000 1500 2000 --output-dir outputs

# generated range: 500..8000 ohm, 16 points
python oscillator_sensor.py --rx-start 500 --rx-stop 8000 --rx-count 16 --output-dir outputs
```

See all options with:

```bash
python oscillator_sensor.py --help
```

Key parameters include the circuit components (`--r1`, `--r2`, `--r3`, `--c`,
`--usat`), tolerance settings (`--tol-r-pct`, `--tol-c-pct`, `--tol-rx-pct`),
Monte-Carlo controls (`--monte-carlo-samples`, `--monte-carlo-seed`), and
`--no-plots` to skip figure generation.

---

## Output

Running the tool writes to the chosen `--output-dir`:

| File | Contents |
|---|---|
| `summary.csv`, `table_rx_gx_f.csv` | frequency table across Rx / Gx |
| `linearity_report.txt`, `gx_vs_frequency.png` | linear/proportional fit + plot |
| `sensitivity_coefficients.csv/.png` | per-component sensitivity |
| `tolerance_report.txt`, `tolerance_monte_carlo_histogram.png` | Monte-Carlo error |
| `nonideal_comparison_points.csv/.png` | ideal vs. non-ideal frequency |
| `r3_sweep.csv/.png` | frequency vs. R3 |
| `nominal_search.csv/.png` | component-set search for a target range |
| `parasitic_capacitance_study.csv/.png` | parasitic-capacitance effect |
| `temperature_study.csv/.png` | temperature drift |
| per-Rx waveform folders | U1/U2 waveform CSVs and plots |

---

## Notes

The tool is deliberately dependency-light: the core simulation uses only the
Python standard library, and `matplotlib` is used for plotting. Monte-Carlo runs
are seeded for reproducibility. The frequency model and sensitivity relations
follow the standard analysis of a comparator-based relaxation oscillator.

---

## License

Released under the MIT License — see [LICENSE](LICENSE).
