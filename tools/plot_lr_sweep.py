"""Plot final validation loss against optimizer LR for W&B runs.

Example:
    python -m tools.plot_lr_sweep --entity trainstation-team --project scaling

The default output is an SVG scatter plot and a CSV with one row per run. Point
colors identify the number of transformer layers by default, or embedding
dimension with ``--group-by width``. Each group gets a quadratic fit in log10(LR).
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import os

import wandb


_COLORS = ["#3366cc", "#dc3912", "#109618", "#990099", "#ff9900", "#0099c6", "#dd4477", "#66aa00"]


def _optimizer_lr(config: dict) -> float | None:
    """Get the swept LR, falling back to the optimizer configs."""
    value = config.get("optimizer_args.*.config.lr")
    if value is not None:
        return float(value)

    optimizer_args = config.get("optimizer_args")
    if isinstance(optimizer_args, dict):
        optimizer_args = [optimizer_args]
    if not isinstance(optimizer_args, list):
        return None

    values = []
    for optimizer_args_item in optimizer_args:
        if not isinstance(optimizer_args_item, dict):
            continue
        optimizer_config = optimizer_args_item.get("config", {})
        if isinstance(optimizer_config, dict) and optimizer_config.get("lr") is not None:
            values.append(float(optimizer_config["lr"]))
    unique_values = set(values)
    return values[0] if values and len(unique_values) == 1 else None


def _num_layers(config: dict) -> int | None:
    model_args = config.get("model_args", {})
    if not isinstance(model_args, dict):
        return None
    pretrained_config = model_args.get("pretrained_config", {})
    if not isinstance(pretrained_config, dict):
        return None
    blocks = pretrained_config.get("blocks")
    if isinstance(blocks, list):
        return len(blocks)
    for key in ("num_layers", "num_hidden_layers", "n_layer"):
        if pretrained_config.get(key) is not None:
            return int(pretrained_config[key])
    return None


def _embedding_dim(config: dict) -> int | None:
    model_args = config.get("model_args", {})
    if not isinstance(model_args, dict):
        return None
    pretrained_config = model_args.get("pretrained_config", {})
    if not isinstance(pretrained_config, dict):
        return None
    embedding = pretrained_config.get("embedding", {})
    if not isinstance(embedding, dict):
        return None
    value = embedding.get("embedding_dim")
    return int(value) if value is not None else None


def _final_val_loss(run) -> float | None:
    """Read the latest validation loss from the W&B summary, scanning history if needed."""
    value = run.summary.get("val/loss")
    if value is not None:
        return float(value)

    final_value = None
    for row in run.scan_history(keys=["val/loss"], page_size=1000):
        if row.get("val/loss") is not None:
            final_value = float(row["val/loss"])
    return final_value


def _collect_runs(entity: str, project: str, tag: str | None) -> list[dict]:
    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}")
    points = []
    skipped = 0
    unfinished = 0
    for run in runs:
        if tag and tag not in (run.tags or []):
            continue
        if run.state != "finished":
            unfinished += 1
            continue

        config = run.config
        lr = _optimizer_lr(config)
        layers = _num_layers(config)
        width = _embedding_dim(config)
        val_loss = _final_val_loss(run)
        if lr is None or layers is None or width is None or val_loss is None:
            skipped += 1
            continue
        points.append(
            {
                "run_id": run.id,
                "run_name": run.name,
                "layers": layers,
                "width": width,
                "optimizer_lr": lr,
                "final_val_loss": val_loss,
                "state": run.state,
                "url": run.url,
            }
        )

    print(
        f"Collected {len(points)} finished runs; skipped {unfinished} unfinished and "
        f"{skipped} with missing LR, layer count, or val/loss."
    )
    return points


def _write_csv(points: list[dict], path: str) -> None:
    columns = ["run_id", "run_name", "layers", "width", "optimizer_lr", "final_val_loss", "state", "url"]
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(points, key=lambda point: (point["width"], point["optimizer_lr"])))


def _fit_quadratic(points: list[dict]) -> tuple[float, float, tuple[float, float, float]] | None:
    """Fit loss = c0 + c1*t + c2*t^2, with t a centered, scaled log10(LR)."""
    xs = [math.log10(point["optimizer_lr"]) for point in points]
    if len(set(xs)) < 3:
        return None
    center = (min(xs) + max(xs)) / 2
    scale = (max(xs) - min(xs)) / 2
    rows = [(1.0, (x - center) / scale, ((x - center) / scale) ** 2) for x in xs]
    ys = [point["final_val_loss"] for point in points]

    matrix = [
        [sum(row[i] * row[j] for row in rows) for j in range(3)] + [sum(row[i] * y for row, y in zip(rows, ys))]
        for i in range(3)
    ]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
        if math.isclose(matrix[pivot][column], 0.0):
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        divisor = matrix[column][column]
        matrix[column] = [value / divisor for value in matrix[column]]
        for row in range(3):
            if row == column:
                continue
            factor = matrix[row][column]
            matrix[row] = [value - factor * pivot_value for value, pivot_value in zip(matrix[row], matrix[column])]

    return center, scale, tuple(matrix[index][3] for index in range(3))


def _write_svg(points: list[dict], path: str, group_by: str = "layers", plot_optimal_lr: bool = True) -> None:
    width, height = 1500, 720
    left, right, top, bottom = 100, 390, 50, 100
    plot_width, plot_height = width - left - right, height - top - bottom
    min_lr = min(point["optimizer_lr"] for point in points)
    max_lr = max(point["optimizer_lr"] for point in points)
    if min_lr <= 0:
        raise ValueError("optimizer LR values must be positive to use the logarithmic x axis")
    if math.isclose(min_lr, max_lr):
        min_lr, max_lr = min_lr / 1.5, max_lr * 1.5

    log_min_lr, log_max_lr = math.log10(min_lr), math.log10(max_lr)
    groups = sorted({point[group_by] for point in points})
    group_label = "embedding dim" if group_by == "width" else "layers"
    colors = {group: _COLORS[index % len(_COLORS)] for index, group in enumerate(groups)}
    fits = {group: _fit_quadratic([point for point in points if point[group_by] == group]) for group in groups}

    def fitted_loss(fit: tuple[float, float, tuple[float, float, float]], log_lr: float) -> float:
        center, scale, (c0, c1, c2) = fit
        t = (log_lr - center) / scale
        return c0 + c1 * t + c2 * t**2

    def raw_coefficients(fit: tuple[float, float, tuple[float, float, float]]) -> tuple[float, float, float]:
        center, scale, (c0, c1, c2) = fit
        a = c2 / scale**2
        b = c1 / scale - 2 * c2 * center / scale**2
        c = c0 - c1 * center / scale + c2 * center**2 / scale**2
        return a, b, c

    minima = []
    for group, fit in fits.items():
        if fit is None:
            continue
        a, b, c = raw_coefficients(fit)
        if a > 0:
            minima.append({group_by: group, "lr": 10 ** (-b / (2 * a)), "loss": c - b**2 / (4 * a)})

    plotted_losses = [point["final_val_loss"] for point in points]
    for group, fit in fits.items():
        if fit is None:
            continue
        group_points = [point for point in points if point[group_by] == group]
        xs = [math.log10(point["optimizer_lr"]) for point in group_points]
        plotted_losses.extend(fitted_loss(fit, min(xs) + (max(xs) - min(xs)) * i / 100) for i in range(101))
    min_loss, max_loss = min(plotted_losses), max(plotted_losses)
    if math.isclose(min_loss, max_loss):
        min_loss, max_loss = min_loss - 0.1, max_loss + 0.1
    y_padding = (max_loss - min_loss) * 0.08
    min_loss -= y_padding
    max_loss += y_padding

    def x_position(lr: float) -> float:
        return left + (math.log10(lr) - log_min_lr) / (log_max_lr - log_min_lr) * plot_width

    def y_position(loss: float) -> float:
        return top + (max_loss - loss) / (max_loss - min_loss) * plot_height

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left + plot_width/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="20">Finished-run validation loss vs optimizer LR by {group_label}</text>',
    ]
    for index in range(6):
        y_value = min_loss + index / 5 * (max_loss - min_loss)
        y = y_position(y_value)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        svg.append(
            f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="13">{y_value:.4f}</text>'
        )

    for lr in sorted({point["optimizer_lr"] for point in points}):
        x = x_position(lr)
        svg.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#eeeeee"/>')
        svg.append(
            f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="sans-serif" font-size="12">{lr:g}</text>'
        )

    svg.extend(
        [
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333333"/>',
            f'<text x="{left + plot_width/2:.1f}" y="{height-28}" text-anchor="middle" font-family="sans-serif" font-size="15">Optimizer LR (log scale)</text>',
            f'<text x="25" y="{top + plot_height/2:.1f}" transform="rotate(-90 25 {top + plot_height/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="15">Final val/loss</text>',
            f'<text x="{width-right+35}" y="{top+15}" font-family="sans-serif" font-size="16" font-weight="bold">Quadratic fits by {group_label}</text>',
            f'<text x="{width-right+35}" y="{top+38}" font-family="sans-serif" font-size="13">x = log10(optimizer.lr)</text>',
        ]
    )
    for group, fit in fits.items():
        if fit is None:
            continue
        group_points = [point for point in points if point[group_by] == group]
        xs = [math.log10(point["optimizer_lr"]) for point in group_points]
        path_points = []
        for index in range(101):
            log_lr = min(xs) + (max(xs) - min(xs)) * index / 100
            path_points.append(f"{x_position(10**log_lr):.1f},{y_position(fitted_loss(fit, log_lr)):.1f}")
        svg.append(
            f'<path d="M{" L".join(path_points)}" fill="none" stroke="{colors[group]}" '
            f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><title>{group} {group_label} quadratic fit</title></path>'
        )

    minima.sort(key=lambda item: item[group_by])

    for item in minima:
        svg.append(
            f'<circle cx="{x_position(item["lr"]):.1f}" cy="{y_position(item["loss"]):.1f}" r="7" '
            f'fill="{colors[item[group_by]]}" stroke="#222222" stroke-width="1.5">'
            f'<title>{item[group_by]} {group_label} fitted minimum: LR={item["lr"]:.6g}, loss={item["loss"]:.6f}</title></circle>'
        )

    equation_y = top + 92
    for group, fit in fits.items():
        if fit is None:
            continue
        a, b, c = raw_coefficients(fit)
        if a <= 0:
            continue
        vertex_lr = 10 ** (-b / (2 * a))
        vertex_loss = c - b**2 / (4 * a)
        text_x = width - right + 35
        svg.extend(
            [
                f'<circle cx="{text_x}" cy="{equation_y-5}" r="5" fill="{colors[group]}"/>',
                f'<text x="{text_x+12}" y="{equation_y}" font-family="sans-serif" font-size="14" font-weight="bold">{group} {group_label}</text>',
                f'<text x="{text_x}" y="{equation_y+25}" font-family="sans-serif" font-size="13">L(x) = {a:.4f}x² {b:+.4f}x {c:+.4f}</text>',
                f'<text x="{text_x}" y="{equation_y+46}" font-family="sans-serif" font-size="12">minimum LR ≈ <tspan font-weight="bold">{vertex_lr:.5f}</tspan>, loss ≈ {vertex_loss:.4f}</text>',
            ]
        )
        equation_y += 88

    if plot_optimal_lr and minima:
        trend_x, trend_top = width - right + 35, height - 116
        trend_left, trend_right, trend_bottom = trend_x + 16, width - 25, height - 28
        lr_min, lr_max = min(item["lr"] for item in minima), max(item["lr"] for item in minima)
        lr_pad = max((lr_max - lr_min) * 0.35, lr_max * 0.015)
        lr_plot_min, lr_plot_max = lr_min - lr_pad, lr_max + lr_pad
        group_min = min(item[group_by] for item in minima)
        group_max = max(item[group_by] for item in minima)

        def trend_x_position(group: float) -> float:
            if group_min == group_max:
                return (trend_left + trend_right) / 2
            return trend_left + (group - group_min) / (group_max - group_min) * (trend_right - trend_left)

        def trend_y_position(lr: float) -> float:
            return trend_bottom - (lr - lr_plot_min) / (lr_plot_max - lr_plot_min) * (trend_bottom - trend_top)

        svg.append(
            f'<text x="{trend_x}" y="{trend_top-25}" font-family="sans-serif" font-size="14" font-weight="bold">Optimal LR vs {group_label}</text>'
        )
        svg.append(
            f'<line x1="{trend_left}" y1="{trend_bottom}" x2="{trend_right}" y2="{trend_bottom}" stroke="#555555"/>'
        )
        svg.append(
            f'<line x1="{trend_left}" y1="{trend_top}" x2="{trend_left}" y2="{trend_bottom}" stroke="#555555"/>'
        )
        for lr, color, label in ((lr_min, "#3366cc", "LR_min"), (lr_max, "#dc3912", "LR_max")):
            y = trend_y_position(lr)
            svg.append(
                f'<line x1="{trend_left}" y1="{y:.1f}" x2="{trend_right}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-width="1.5" stroke-dasharray="4 3"><title>{label} across all width minima</title></line>'
            )
        for item in minima:
            x, y = trend_x_position(item[group_by]), trend_y_position(item["lr"])
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[item[group_by]]}"/>')
            svg.append(
                f'<text x="{x:.1f}" y="{trend_bottom+13}" text-anchor="middle" font-family="sans-serif" font-size="10">{item[group_by]}</text>'
            )

    for point in points:
        x, y = x_position(point["optimizer_lr"]), y_position(point["final_val_loss"])
        tooltip = html.escape(
            f"{point['run_name']} | {point['width']} embedding dim | lr={point['optimizer_lr']:g} | val/loss={point['final_val_loss']:.6f}"
        )
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[point[group_by]]}" fill-opacity="0.82"><title>{tooltip}</title></circle>'
        )

    legend_x, legend_y = left, height - 54
    for group in groups:
        svg.append(f'<circle cx="{legend_x}" cy="{legend_y}" r="5" fill="{colors[group]}"/>')
        svg.append(
            f'<text x="{legend_x+11}" y="{legend_y+5}" font-family="sans-serif" font-size="13">{group} {group_label}</text>'
        )
        legend_x += 115
    svg.append("</svg>")
    with open(path, "w") as svg_file:
        svg_file.write("\n".join(svg))


def _write_optimal_lr_fit_svg(points: list[dict], path: str) -> None:
    minima = []
    widths = sorted({point["width"] for point in points})
    for width in widths:
        fit = _fit_quadratic([point for point in points if point["width"] == width])
        if fit is None:
            continue
        center, scale, (c0, c1, c2) = fit
        a = c2 / scale**2
        b = c1 / scale - 2 * c2 * center / scale**2
        c = c0 - c1 * center / scale + c2 * center**2 / scale**2
        if a > 0:
            minima.append({"width": width, "lr": 10 ** (-b / (2 * a)), "loss": c - b**2 / (4 * a)})

    if len(minima) < 3:
        raise ValueError("at least three convex bowl minima are required for the optimal-LR fit")

    fit_minima, target = minima[:-1], minima[-1]
    fit_xs = [item["width"] for item in fit_minima]
    fit_ys = [item["lr"] for item in fit_minima]
    mean_x, mean_y = sum(fit_xs) / len(fit_xs), sum(fit_ys) / len(fit_ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(fit_xs, fit_ys)) / sum((x - mean_x) ** 2 for x in fit_xs)
    intercept = mean_y - slope * mean_x
    target_x = target["width"]
    predicted_lr = intercept + slope * target_x

    width, height = 1100, 650
    left, right, top, bottom = 100, 55, 65, 85
    plot_width, plot_height = width - left - right, height - top - bottom
    min_x, max_x = min(*fit_xs, target_x), max(*fit_xs, target_x)
    x_padding = (max_x - min_x) * 0.08
    min_x, max_x = min_x - x_padding, max_x + x_padding
    lrs = [item["lr"] for item in minima] + [predicted_lr]
    min_lr, max_lr = min(lrs), max(lrs)
    y_padding = max((max_lr - min_lr) * 0.12, max_lr * 0.02)
    min_lr, max_lr = min_lr - y_padding, max_lr + y_padding

    def x_position(width_value: float) -> float:
        return left + (width_value - min_x) / (max_x - min_x) * plot_width

    def y_position(lr: float) -> float:
        return top + (max_lr - lr) / (max_lr - min_lr) * plot_height

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">Optimal LR vs embedding dimension</text>',
        f'<text x="{width/2:.1f}" y="52" text-anchor="middle" font-family="sans-serif" font-size="13">Fit widths {fit_minima[0]["width"]}–{fit_minima[-1]["width"]}; extrapolate to width {target["width"]}</text>',
    ]

    for index in range(6):
        lr = min_lr + index / 5 * (max_lr - min_lr)
        y = y_position(lr)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        svg.append(
            f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="13">{lr:.5f}</text>'
        )

    for item in minima:
        x = x_position(item["width"])
        svg.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#eeeeee"/>')
        svg.append(
            f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="sans-serif" font-size="12">{item["width"]}</text>'
        )

    svg.extend(
        [
            f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333333"/>',
            f'<text x="{left+plot_width/2:.1f}" y="{height-25}" text-anchor="middle" font-family="sans-serif" font-size="15">Embedding dimension</text>',
            f'<text x="25" y="{top+plot_height/2:.1f}" transform="rotate(-90 25 {top+plot_height/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="15">Optimal optimizer LR</text>',
        ]
    )

    line_min, line_max = min(*fit_xs, target_x), max(*fit_xs, target_x)
    line_points = []
    for index in range(101):
        width_value = line_min + (line_max - line_min) * index / 100
        line_points.append(f"{x_position(width_value):.1f},{y_position(intercept+slope*width_value):.1f}")
    svg.append(
        f'<path d="M{" L".join(line_points)}" fill="none" stroke="#222222" stroke-width="2" '
        f'stroke-dasharray="7 4"><title>Linear fit to first {len(fit_minima)} optimal LRs, extrapolated to width {target["width"]}</title></path>'
    )

    for index, item in enumerate(minima):
        x, y = x_position(item["width"]), y_position(item["lr"])
        color = _COLORS[index % len(_COLORS)]
        role = "held-out actual minimum" if item == target else "fit point"
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#222222" stroke-width="1.3"><title>width {item["width"]}: {role}, optimal LR={item["lr"]:.6g}</title></circle>'
        )

    predicted_x, predicted_y = x_position(target_x), y_position(predicted_lr)
    svg.append(
        f'<path d="M{predicted_x-7:.1f},{predicted_y-7:.1f} L{predicted_x+7:.1f},{predicted_y+7:.1f} '
        f'M{predicted_x-7:.1f},{predicted_y+7:.1f} L{predicted_x+7:.1f},{predicted_y-7:.1f}" '
        f'fill="none" stroke="#111111" stroke-width="2"><title>width {target["width"]} predicted optimal LR {predicted_lr:.6g}; actual fitted bowl optimal LR {target["lr"]:.6g}</title></path>'
    )
    svg.append("</svg>")
    with open(path, "w") as svg_file:
        svg_file.write("\n".join(svg))


def main() -> None:
    parser = argparse.ArgumentParser(description="plot final W&B validation loss against optimizer LR")
    parser.add_argument("--entity", default="trainstation-team")
    parser.add_argument("--project", default="scaling")
    parser.add_argument(
        "--tag", default="depth-scaling", help="only include runs with this tag; use an empty string for all"
    )
    parser.add_argument(
        "--no-optimal-lr-plot", action="store_true", help="hide the right-side optimal LR vs layers plot"
    )
    parser.add_argument("--group-by", choices=("layers", "width"), default="layers")
    parser.add_argument("--output", default="lr-sweep.svg", help="output SVG path")
    parser.add_argument("--csv", default=None, help="CSV path; defaults to the SVG path with a .csv suffix")
    args = parser.parse_args()

    points = _collect_runs(args.entity, args.project, args.tag or None)
    if not points:
        parser.error("no runs had a final val/loss, optimizer LR, and layer count")

    csv_path = args.csv or os.path.splitext(args.output)[0] + ".csv"
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    _write_svg(points, args.output, group_by=args.group_by, plot_optimal_lr=not args.no_optimal_lr_plot)
    _write_csv(points, csv_path)
    print(f"Wrote plot to {args.output}")
    print(f"Wrote run data to {csv_path}")
    if args.group_by == "width":
        optimal_lr_path = os.path.splitext(args.output)[0] + "-optimal-lr-vs-width.svg"
        _write_optimal_lr_fit_svg(points, optimal_lr_path)
        print(f"Wrote optimal-LR fit to {optimal_lr_path}")


if __name__ == "__main__":
    main()
