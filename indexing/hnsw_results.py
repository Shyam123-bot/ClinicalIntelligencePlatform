"""Render the Step 7 benchmark tables, recommendation and recall/latency plots."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def recommend(results):
    sweep_threshold = min(row["full_scan_threshold"] for row in results)
    groups = defaultdict(list)
    for row in results:
        if row["full_scan_threshold"] == sweep_threshold and row["path"] == "hnsw":
            groups[row["m"], row["ef_construction"], row["ef_search"]].append(row)
    choices = [{
        "m": m, "ef_construction": construction, "ef_search": search,
        "min_recall": min(row["recall"] for row in rows), "worst_p95_ms": max(row["p95_ms"] for row in rows),
    } for (m, construction, search), rows in groups.items() if len(rows) == 4]
    if not choices:
        return None
    target = 0.99 if any(item["min_recall"] >= .99 for item in choices) else .95
    passing = [item for item in choices if item["min_recall"] >= target]
    if not passing:
        return max(choices, key=lambda item: (item["min_recall"], -item["worst_p95_ms"]))
    fastest = min(item["worst_p95_ms"] for item in passing)
    competitive = [item for item in passing if item["worst_p95_ms"] <= fastest * 1.1]
    return min(competitive, key=lambda item: (item["m"], item["ef_construction"], item["ef_search"]))


def plot(results, path):
    sweep_threshold = min(row["full_scan_threshold"] for row in results)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    fig.subplots_adjust(bottom=.15, top=.90, hspace=.40, wspace=.25)
    colors = plt.get_cmap("tab10").colors
    builds = sorted({(row["m"], row["ef_construction"]) for row in results if row["full_scan_threshold"] == sweep_threshold})
    handles = {}
    for axis, (mode, k) in zip(axes.flat, ((mode, k) for mode in ("unfiltered", "study") for k in (10, 50))):
        rows = [row for row in results if row["mode"] == mode and row["k"] == k]
        for build_index, (m, construction) in enumerate(builds):
            series = sorted((row for row in rows if (row["m"], row["ef_construction"]) == (m, construction)
                             and row["path"] == "hnsw" and row["full_scan_threshold"] == sweep_threshold),
                            key=lambda row: row["ef_search"])
            if series:
                label = f"M {m} · construction {construction}"
                handles[label], = axis.plot([row["p95_ms"] for row in series],
                                            [100 * row["recall"] for row in series],
                                            "o-", color=colors[build_index], label=label, markersize=4, alpha=.8)
        controls = [row for row in rows if row["full_scan_threshold"] != sweep_threshold or row["path"] != "hnsw"]
        for row in controls:
            label = f"Planner control ({row['path']})" if row["full_scan_threshold"] != sweep_threshold else row["path"]
            handles[label] = axis.scatter(row["p95_ms"], 100 * row["recall"], label=label, marker="x", color="#222")
        for line in (95, 99):
            axis.axhline(line, linestyle=":", linewidth=.8, color="#667085")
        axis.set(title=f"{mode.capitalize()} · top {k}", xlabel="P95 query latency (ms)", ylabel=f"Recall@{k} (%)")
        axis.grid(alpha=.18)
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Qdrant HNSW · exact-neighbor recall versus latency")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def render(directory):
    data = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    results = data["results"]
    if not results:
        raise ValueError("No benchmark rows are available")
    with (directory / "search-results.csv").open("w", newline="", encoding="utf-8") as file:
        fields = list(results[0])
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({**row, "path_counts": json.dumps(row["path_counts"], sort_keys=True)})
    plot(results, directory / "recall-latency.png")
    recommendation = recommend(results)
    (directory / "recommendation.json").write_text(json.dumps(recommendation, indent=2) + "\n", encoding="utf-8")
    return recommendation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(render(parser.parse_args().directory), indent=2))
