#!/usr/bin/env python3
"""Compute and plot GEMM BER from measured integer counts."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import tempfile


def natural_key(label):
    return tuple((0, int(part)) if part.isdigit() else (1, part.lower())
                 for part in re.split(r'(\d+)', label))


def voltage_legend_label(label):
    match = re.fullmatch(r'(\d+)[Vv](\d+)', label)
    return f'{match[1]}.{match[2]}V' if match else label


def arithmetic_intensity(shape):
    m, n, k = shape
    return 2 * m * n * k / (4 * (m * k + k * n + m * n))


def read_counts(path):
    records = []
    points = set()
    voltages = {"voltage_0V62", "voltage_0V63", "voltage_0V64"}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            voltage = row["voltage"]
            m, n, k = shape = tuple(int(row[x]) for x in ("m", "n", "k"))
            errors, bits = int(row["bit_errors"]), int(row["bits_compared"])
            iterations = int(row["iterations_verified"])
            if iterations != 100:
                raise ValueError(f"Figure 17 requires 100 runs per point, got {iterations} for {voltage} {shape}")
            if voltage not in voltages or (voltage, shape) in points or min(shape) <= 0:
                raise ValueError(f"Invalid or duplicate measurement: {voltage} {shape}")
            if bits != 32*m*n*iterations or not 0 <= errors <= bits:
                raise ValueError(f"Invalid bit counts: {voltage} {shape}")
            points.add((voltage, shape))
            records.append(dict(row, m=m, n=n, k=k, voltage_label=voltage.removeprefix("voltage_"),
                                arithmetic_intensity_flop_per_byte=arithmetic_intensity(shape),
                                ber=errors/bits))
    if len(points) != 30 or len({shape for _, shape in points}) != 10:
        raise ValueError("Expected 10 GEMMs at all three voltages")
    return records


def plot(records, destination):
    with tempfile.TemporaryDirectory(prefix='rsn_ber_mpl_') as cache:
        original = os.environ.get('MPLCONFIGDIR')
        if original is None:
            os.environ['MPLCONFIGDIR'] = cache
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import seaborn as sns
            from matplotlib.backends.backend_pdf import PdfPages
        finally:
            if original is None:
                os.environ.pop('MPLCONFIGDIR', None)
        gemms = sorted({(r['m'], r['n'], r['k']) for r in records},
                       key=lambda shape: (arithmetic_intensity(shape), math.prod(shape), shape))
        voltages = sorted({r['voltage'] for r in records}, key=natural_key)
        lookup = {(r['voltage'], (r['m'], r['n'], r['k'])): r for r in records}
        positives = [r['ber'] for r in records if r['ber'] > 0]
        threshold = min(positives) / 10 if positives else 1e-10
        top = max(positives) * 3 if positives else 1e-8

        colors = sns.color_palette('rainbow', n_colors=len(voltages))

        def configure(axis):
            axis.set_yscale('symlog', linthresh=threshold, linscale=0.7)
            axis.set_ylim(0, top)
            axis.set_ylabel('BER', fontweight='bold')
            axis.grid(True, axis='y', which='both', linestyle='--')

        with plt.rc_context(), PdfPages(destination) as pdf:
            sns.set_theme(style="white")
            plt.rcParams["font.family"] = "Serif"
            figure, axis = plt.subplots(figsize=(6.2, 2.2), layout='constrained')
            for number, voltage in enumerate(voltages):
                points = [lookup.get((voltage, gemm)) for gemm in gemms]
                y = [point['ber'] if point else float('nan') for point in points]
                label = voltage_legend_label(next(r['voltage_label'] for r in records if r['voltage'] == voltage))

                color = colors[number]
                marker = {'0.62V': 's', '0.63V': '^', '0.64V': 's'}.get(label, 'o')


                sns.lineplot(x=list(range(len(gemms))), y=y, estimator=None,
                             sort=False, marker=marker, markersize=9, linewidth=2.5,
                             markeredgecolor='black', markeredgewidth=1.2,
                             markerfacecolor=color,
                             color=color, label=label, ax=axis)
                axis.lines[-1].set_data(range(len(gemms)), y)
            configure(axis)
            axis.set_xticks(range(len(gemms)),
                           ['\u00d7'.join(map(str, gemm)) + rf' $\mathbf{{G_{{{index}}}}}$'
                            for index, gemm in enumerate(gemms)], rotation=20, ha='right')

            axis.tick_params(axis='x', which='major', bottom=True, top=False,
                             direction='out', length=4, width=0.8, color='black')
            axis.legend(title=None, ncol=len(voltages), loc='lower center',
                        bbox_to_anchor=(0.5, 1.02), frameon=False,
                        )
            pdf.savefig(figure)
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = read_counts(args.counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(records, args.output)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
