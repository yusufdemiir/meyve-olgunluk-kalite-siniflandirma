#!/usr/bin/env python3
"""Metadata temelli, deterministik grup ayrımı; model sonucu okumaz.
python3 build_split.py --output-dir <yeni_dizin>
Görüntü okumaz/değiştirmez; girdi snapshot'ı inputs/ altındadır.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .schema import (
    CLASS_MAPPING,
    EXCLUSION_FIELDS,
    LINEAGE_FIELDS,
    MANIFEST_FIELDS,
    SPLITS,
    TRANSFORM_ID,
    read_csv,
    write_csv,
)

HERE = Path(__file__).resolve().parent
VERSION = "k1-group-split-v1.0.0"


def group_id(task, ids):
    return (
        task
        + "_group_"
        + hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:20]
    )


def objective(counts, targets, totals):
    # Eşit sınıf önemini destekleyen normalize karesel sapma + toplam boyut sapması.
    error = counts - targets
    return float(
        np.sum(error**2 / totals) + 0.25 * np.sum(error.sum(axis=1) ** 2) / totals.sum()
    )


def assign_groups(vectors, seed=42):
    """En büyük gruplar önce, seed'li eşitlik sırası; en iyi tek taşıma/takas iyileştirmesi.
    Kayıp yalnız sınıf/split sayılarından hesaplanır. Her grup tek parçada kalır.
    """
    vectors = np.asarray(vectors, dtype=np.int64)
    totals = vectors.sum(axis=0).astype(np.float64)
    targets = np.array([0.70, 0.15, 0.15])[:, None] * totals
    rng = np.random.default_rng(seed)
    random_order = rng.permutation(len(vectors))
    order = sorted(random_order, key=lambda i: -float(np.sum(vectors[i] / totals)))
    assignment = np.full(len(vectors), -1, dtype=np.int64)
    counts = np.zeros_like(targets)
    for i in order:
        costs = []
        for part in range(3):
            trial = counts.copy()
            trial[part] += vectors[i]
            costs.append(objective(trial, targets, totals))
        part = int(np.argmin(costs))
        assignment[i] = part
        counts[part] += vectors[i]
    if np.any(counts == 0):
        raise RuntimeError(
            "Başlangıç ayrımında bir sınıf eksik; bu veri için elle inceleme gerekiyor"
        )
    history = [objective(counts, targets, totals)]
    # Tam deterministik tarama. Bir adım: sınıf varlığını bozmayan en iyi taşıma/takas.
    for iteration in range(200):
        best_delta, action = -1e-10, None
        err = counts - targets
        for src in range(3):
            ids = np.where(assignment == src)[0]
            v = vectors[ids].astype(np.float64)
            for dst in range(3):
                if src == dst:
                    continue
                delta = np.sum(
                    (2 * v * (err[dst] - err[src]) + 2 * v * v) / totals, axis=1
                )
                size = v.sum(axis=1)
                delta += (
                    0.25
                    * (2 * size * (err[dst].sum() - err[src].sum()) + 2 * size * size)
                    / totals.sum()
                )
                delta[np.any(counts[src] - v < 1, axis=1)] = np.inf
                k = int(np.argmin(delta)) if len(delta) else None
                if k is not None and delta[k] < best_delta:
                    best_delta = float(delta[k])
                    action = ("move", int(ids[k]), dst)
        for left in range(3):
            for right in range(left + 1, 3):
                ia, ib = (
                    np.where(assignment == left)[0],
                    np.where(assignment == right)[0],
                )
                if not len(ia) or not len(ib):
                    continue
                change = vectors[ib][None, :, :].astype(float) - vectors[ia][:, None, :]
                delta = np.sum(
                    (2 * change * (err[left] - err[right]) + 2 * change * change)
                    / totals,
                    axis=2,
                )
                size = change.sum(axis=2)
                delta += (
                    0.25
                    * (
                        2 * size * (err[left].sum() - err[right].sum())
                        + 2 * size * size
                    )
                    / totals.sum()
                )
                bad = np.any(counts[left] + change < 1, axis=2) | np.any(
                    counts[right] - change < 1, axis=2
                )
                delta[bad] = np.inf
                at = np.unravel_index(int(np.argmin(delta)), delta.shape)
                if delta[at] < best_delta:
                    best_delta = float(delta[at])
                    action = ("swap", int(ia[at[0]]), int(ib[at[1]]))
        if action is None:
            break
        if action[0] == "move":
            _, i, dst = action
            src = int(assignment[i])
            counts[src] -= vectors[i]
            counts[dst] += vectors[i]
            assignment[i] = dst
        else:
            _, i, j = action
            left, right = int(assignment[i]), int(assignment[j])
            change = vectors[j] - vectors[i]
            counts[left] += change
            counts[right] -= change
            assignment[i], assignment[j] = right, left
        history.append(objective(counts, targets, totals))
        assert history[-1] < history[-2] - 1e-10
    return assignment, {
        "algorithm": VERSION,
        "seed": seed,
        "refinement_steps": len(history) - 1,
        "max_steps": 200,
        "objective_start": history[0],
        "objective_end": history[-1],
        "converged_no_improving_move_or_swap": action is None,
        "model_results_used": False,
    }


def build(output_dir, inputs_dir=HERE / "inputs"):
    inventory = read_csv(Path(inputs_dir) / "audit_inventory.csv")
    old_exclusions = read_csv(Path(inputs_dir) / "exclusion_candidates_stage2.csv")
    policy = json.loads((Path(inputs_dir) / "working_policy.json").read_text())
    assert policy["seed"] == 42 and policy["ratios"] == {
        "train": 0.7,
        "val": 0.15,
        "test": 0.15,
    }
    excluded = {r["sample_id"] for r in old_exclusions}
    assert len(excluded) == 76
    byid = {r["sample_id"]: r for r in inventory}
    assert len(byid) == len(inventory) == 3163 and excluded <= set(byid)
    active = [dict(r) for r in inventory if r["sample_id"] not in excluded]
    paths = {r["relative_path"]: r for r in active}
    old_merge = {
        paths[p]["candidate_group_id"]
        for p in policy["merge_full_previous_groups_for_paths"]
    }
    assert len(old_merge) == 2
    merged_members = sorted(
        r["sample_id"]
        for r in active
        if r["task"] == "ripeness" and r["candidate_group_id"] in old_merge
    )
    assert len(merged_members) == 20
    new_group = group_id("ripeness", merged_members)
    for r in active:
        r["group_id"] = (
            new_group if r["sample_id"] in merged_members else r["candidate_group_id"]
        )
    bygroup = defaultdict(list)
    for r in active:
        bygroup[(r["task"], r["group_id"])].append(r)
    assignments = {}
    algorithm = []
    for task in CLASS_MAPPING:
        keys = sorted(k for k in bygroup if k[0] == task)
        classes = list(CLASS_MAPPING[task])
        vectors = [
            [sum(r["class_name"] == cls for r in bygroup[k]) for cls in classes]
            for k in keys
        ]
        parts, info = assign_groups(vectors, 42)
        algorithm.append({"task": task, **info})
        assignments.update({key: SPLITS[int(parts[i])] for i, key in enumerate(keys)})
    manifest = []
    lineage = []
    source_map = []
    for r in sorted(active, key=lambda x: x["sample_id"]):
        manifest.append(
            {
                k: r[k]
                for k in [
                    "sample_id",
                    "task",
                    "dataset_id",
                    "relative_path",
                    "class_name",
                ]
            }
            | {
                "label": CLASS_MAPPING[r["task"]][r["class_name"]],
                "group_id": r["group_id"],
                "split": assignments[(r["task"], r["group_id"])],
                "sha256": r["sha256"],
            }
        )
        lineage.append(
            {
                "sample_id": r["sample_id"],
                "task": r["task"],
                "dataset_id": r["dataset_id"],
                "source_relative_path": r["relative_path"],
                "source_sha256": r["sha256"],
                "relative_path": r["relative_path"],
                "sha256": r["sha256"],
                "transform_id": TRANSFORM_ID,
            }
        )
        source_map.append(
            {
                "sample_id": r["sample_id"],
                "source_archive_project_relative_path": r["source_archive"],
                "archive_member_path": r["source_relative_path"],
                "archive_member_sha256": r["source_sha256"],
                "data_root_relative_path": r["relative_path"],
            }
        )
    exclusions = []
    for r in sorted(old_exclusions, key=lambda r: r["sample_id"]):
        orig = byid[r["sample_id"]]
        exclusions.append(
            {
                "sample_id": r["sample_id"],
                "task": r["task"],
                "dataset_id": r["dataset_id"],
                "source_relative_path": orig["relative_path"],
                "source_sha256": orig["sha256"],
                "class_name": r["class_name"],
                "reason": r["reason"],
                "related_sample_ids": r["related_sample_ids"],
                "review_notes": "User stage4 K1 working policy: exclude both members from use manifest; originals retained. Not whole-team or human-visual approval.",
            }
        )
    group_rows = []
    for (task, gid), members in sorted(bygroup.items()):
        group_rows.append(
            {
                "task": task,
                "group_id": gid,
                "split": assignments[(task, gid)],
                "size": len(members),
                "class_counts": json.dumps(
                    dict(sorted(Counter(r["class_name"] for r in members).items())),
                    sort_keys=True,
                ),
                "previous_group_ids": ";".join(
                    sorted({r["candidate_group_id"] for r in members})
                ),
                "member_sample_ids": ";".join(sorted(r["sample_id"] for r in members)),
                "reason": policy["merge_reason"]
                if gid == new_group
                else "preserve_stage2_conservative_group",
                "identity_claim": "not_verified_physical_fruit",
            }
        )
    stats = []
    for task, mapping in CLASS_MAPPING.items():
        taskrows = [r for r in manifest if r["task"] == task]
        for cls in list(mapping) + ["ALL"]:
            subset = [r for r in taskrows if cls == "ALL" or r["class_name"] == cls]
            for part, ratio in zip(SPLITS, [0.7, 0.15, 0.15]):
                selected = [r for r in subset if r["split"] == part]
                n = len(selected)
                total = len(subset)
                stats.append(
                    {
                        "task": task,
                        "class_name": cls,
                        "split": part,
                        "count": n,
                        "total": total,
                        "target_ratio": ratio,
                        "target_count": format(total * ratio, ".6f"),
                        "count_deviation": format(n - total * ratio, ".6f"),
                        "actual_percent": format(100 * n / total, ".6f"),
                        "deviation_percentage_points": format(
                            100 * (n / total - ratio), ".6f"
                        ),
                        "group_count": len({r["group_id"] for r in selected}),
                    }
                )
    decision = {
        **policy,
        "ripeness_previous_groups": 163,
        "ripeness_new_groups": len(
            {r["group_id"] for r in manifest if r["task"] == "ripeness"}
        ),
        "quality_groups": len(
            {r["group_id"] for r in manifest if r["task"] == "quality"}
        ),
        "ambon_previous_group_ids": sorted(old_merge),
        "ambon_merged_group_id": new_group,
        "ambon_merged_members": merged_members,
        "ambon_merged_size": len(merged_members),
        "final_freeze": False,
        "human_visual_approval_claimed": False,
        "whole_team_approval_claimed": False,
    }
    products = {
        "manifest.csv": (manifest, MANIFEST_FIELDS),
        "lineage.csv": (lineage, LINEAGE_FIELDS),
        "exclusions.csv": (exclusions, EXCLUSION_FIELDS),
        "groups.csv": (group_rows, list(group_rows[0])),
        "source_archives.csv": (source_map, list(source_map[0])),
        "split_distribution.csv": (stats, list(stats[0])),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(products) + [
        "class_mapping.json",
        "working_decisions.json",
        "split_algorithm.json",
        "manifest.sha256",
    ]
    if any((out / name).exists() for name in names):
        raise FileExistsError("Çıktı dosyası mevcut; yeni boş çıktı dizini kullanın")
    for name, (data, fields) in products.items():
        write_csv(out / name, data, fields)
    for name, obj in [
        ("class_mapping.json", CLASS_MAPPING),
        ("working_decisions.json", decision),
        ("split_algorithm.json", algorithm),
    ]:
        with (out / name).open("x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write("\n")
    digest = hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest()
    with (out / "manifest.sha256").open("x", encoding="utf-8") as f:
        f.write(digest + "  manifest.csv\n")
    return {
        "manifest_sha256": digest,
        "manifest_rows": len(manifest),
        "excluded_rows": len(exclusions),
        "groups": Counter(r["task"] for r in group_rows),
        "algorithm": algorithm,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inputs-dir", type=Path, default=HERE / "inputs")
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.output_dir, args.inputs_dir), ensure_ascii=False, indent=2
        )
    )
