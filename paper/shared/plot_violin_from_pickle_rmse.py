import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter, MaxNLocator
from utils import load_pickle


def save_box_style_legend(output, start_idx, end_idx, box_colors, conditions):
    legend_elements = [
        plt.Rectangle(
            (0, 0), 1, 1,
            facecolor=box_colors[condition],
            edgecolor='black',
            linewidth=1,
            label=condition
        )
        for condition in conditions
    ]

    fig_h = max(0.8, 0.35 * len(conditions))
    fig_leg = plt.figure(figsize=(5, fig_h))

    fig_leg.legend(
        handles=legend_elements,
        loc='center',
        ncol=1,
        frameon=False,
        handlelength=1.5,
        handleheight=1.5
    )

    fig_leg.savefig(
        f'{output}No.{start_idx}-No.{end_idx}_box_legend.png',
        dpi=300,
        bbox_inches='tight',
        transparent=True
    )
    plt.close(fig_leg)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str)
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--end_idx', type=int, default=20000)
    parser.add_argument('--mask', type=str, default=None)
    parser.add_argument('--all_spots', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    start_idx = args.start_idx
    end_idx = args.end_idx
    all_spots = args.all_spots

    output = (
        args.output + 'gene_metrics_comparison_all_spots/'
        if all_spots
        else args.output + 'gene_metrics_comparison/'
    )

    output = (
        output + args.mask.split('/')[-1].split('.')[0] + '/'
        if args.mask is not None
        else output + 'no_mask/'
    )

    x = load_pickle(f'{output}No.{start_idx}-No.{end_idx}_metrics_data.pickle')

    metrics = ['RMSE', 'MAE']

    default_condition_order = [
        'Downsampled-Observed',
        'Downsampled-Imputation'
    ]

    detected_conditions = []
    for metric in metrics:
        if metric in x:
            detected_conditions.extend(list(x[metric].keys()))

    detected_conditions = list(dict.fromkeys(detected_conditions))

    conditions = [
        c for c in default_condition_order if c in detected_conditions
    ] + [
        c for c in detected_conditions if c not in default_condition_order
    ]

    data = []

    for metric in metrics:
        if metric not in x:
            continue

        for condition in conditions:
            if condition not in x[metric]:
                continue

            values = x[metric][condition]
            for v in values:
                data.append({
                    'Metric': metric,
                    'Condition': condition,
                    'Value': v
                })

    df = pd.DataFrame(data)

    if df.empty:
        raise ValueError("No RMSE/MAE data found for plotting.")

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['ytick.labelsize'] = 15

    df['Group'] = df['Metric'] + '|' + df['Condition']

    # Default colors
    box_colors = {
        'Downsampled-Observed': '#F6C6AE',
        'Downsampled-Imputation': '#A0DBFB',
    }

    point_colors = {
        'Downsampled-Observed': (233 / 255, 133 / 255, 50 / 255),
        'Downsampled-Imputation': (9 / 255, 118 / 255, 160 / 255),
    }

    # Extra colors:
    # first extra = blue
    # second extra = pink-purple
    extra_conditions = [
        c for c in conditions if c not in box_colors
    ]

    extra_box_palette_base = [
        '#B8D8F8',  # extra 1 light blue
        '#E6C6F2',  # extra 2 light pink-purple
    ]

    extra_point_palette_base = [
        '#2F80ED',  # extra 1 blue
        '#A23EBC',  # extra 2 pink-purple
    ]

    for i, condition in enumerate(extra_conditions):
        box_colors[condition] = extra_box_palette_base[i % len(extra_box_palette_base)]
        point_colors[condition] = extra_point_palette_base[i % len(extra_point_palette_base)]

    valid_groups = set(df['Group'])
    all_groups = []

    for i, metric in enumerate(metrics):
        for condition in conditions:
            group = f'{metric}|{condition}'
            if group in valid_groups:
                all_groups.append(group)

        if i != len(metrics) - 1:
            all_groups.append('SPACER')

    plt.figure(figsize=(7, 6))

    plt.style.use('default')
    ax = plt.gca()

    positions = np.arange(len(all_groups))
    box_width = 0.6

    for pos, group in zip(positions, all_groups):
        if group == 'SPACER':
            continue

        metric, condition = group.split('|')
        subset = df[df['Group'] == group]

        if not subset.empty:
            plt.boxplot(
                subset['Value'],
                positions=[pos],
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(
                    facecolor=box_colors[condition],
                    edgecolor='black',
                    linewidth=1
                ),
                whiskerprops=dict(color='black', linewidth=1),
                capprops=dict(color='black', linewidth=1),
                medianprops=dict(
                    color='black',
                    linewidth=1.5,
                    linestyle='--'
                )
            )

    rng = np.random.default_rng(0)

    for pos, group in zip(positions, all_groups):
        if group == 'SPACER':
            continue

        metric, condition = group.split('|')
        subset = df[df['Group'] == group]

        if not subset.empty:
            x_jitter = rng.normal(0, 0.06, size=len(subset))

            plt.scatter(
                x=pos + x_jitter,
                y=subset['Value'],
                color=point_colors[condition],
                alpha=0.8,
                s=5,
                edgecolor='gray',
                linewidths=0.5,
                zorder=10
            )

    max_value = np.nanpercentile(df['Value'], 99)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.yaxis.get_major_formatter().set_scientific(True)
    ax.yaxis.get_major_formatter().set_powerlimits((-5, 5))

    ax.set(
        xlim=(positions[0] - 0.5, positions[-1] + 0.5),
        ylim=(0, max_value * 1.2),
        xticks=[],
        xticklabels=[],
        ylabel=None
    )

    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune=None))
    ax.grid(True, axis='y', color='#EBEBEB', linewidth=0.8)
    ax.grid(True, axis='x', color='#EBEBEB', linewidth=0.5, alpha=0.3)
    ax.tick_params(left=True, bottom=False)

    save_box_style_legend(
        output=output,
        start_idx=start_idx,
        end_idx=end_idx,
        box_colors=box_colors,
        conditions=conditions
    )

    plt.tight_layout()
    plt.savefig(
        f'{output}No.{start_idx}-No.{end_idx}_final_violin_rmse.png',
        dpi=300,
        bbox_inches='tight'
    )
    plt.close()


if __name__ == "__main__":
    main()