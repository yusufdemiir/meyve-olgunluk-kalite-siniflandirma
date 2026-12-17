#!/usr/bin/env python3
"""K1 aday paketine ait doğrulayıcı; olmayan ortak validate_manifest API'sini kullanmaz."""

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

from .schema import (
    CLASS_MAPPING,
    EXCLUSION_FIELDS,
    LINEAGE_FIELDS,
    MANIFEST_FIELDS,
    SPLITS,
    TRANSFORM_ID,
    check_record,
    read_csv,
    safe_path,
)

HERE = Path(__file__).resolve().parent


class ValidationError(ValueError):
    pass


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_candidate(bundle, data_root, *, inputs_dir=None, verify_files=True):
    bundle = Path(bundle)
    inputs_dir = bundle / "inputs" if inputs_dir is None else Path(inputs_dir)
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise ValidationError(name + ": " + str(detail))

    manifest = read_csv(bundle / "manifest.csv")
    lineage = read_csv(bundle / "lineage.csv")
    exc = read_csv(bundle / "exclusions.csv")
    groups = read_csv(bundle / "groups.csv")
    inventory = read_csv(inputs_dir / "audit_inventory.csv")
    oldexc = read_csv(inputs_dir / "exclusion_candidates_stage2.csv")
    byinput = {r["sample_id"]: r for r in inventory}
    expected_excluded = {r["sample_id"] for r in oldexc}
    expected_active = set(byinput) - expected_excluded
    try:
        for r in manifest:
            check_record(r)
    except (ValueError, KeyError, TypeError) as e:
        raise ValidationError("manifest_schema: " + str(e)) from e
    check(
        "manifest_schema",
        bool(manifest) and list(manifest[0]) == MANIFEST_FIELDS,
        "PDF9alanı ve sınıf/etiket/split/hash biçimi",
    )
    check(
        "lineage_schema",
        bool(lineage) and all(list(r) == LINEAGE_FIELDS for r in lineage),
        "PDF8köken alanı",
    )
    check(
        "exclusions_schema",
        bool(exc) and all(list(r) == EXCLUSION_FIELDS for r in exc),
        "PDF9dışlama alanı",
    )
    ids = [r["sample_id"] for r in manifest]
    byid = {r["sample_id"]: r for r in manifest}
    check(
        "active_exact_once",
        len(ids) == len(set(ids)) == 3087 and set(ids) == expected_active,
        "Tüm1960+1127aktif ID tam bir kez",
    )
    check(
        "unique_paths",
        len({r["relative_path"] for r in manifest}) == len(manifest),
        "Her aktif dosya bir kez",
    )
    excluded = {r["sample_id"] for r in exc}
    check(
        "exact_76_excluded",
        len(exc) == len(excluded) == 76 and excluded == expected_excluded,
        "Yalnız onaylanmış çalışma politikasındaki76ID",
    )
    check(
        "no_excluded_in_manifest",
        not (set(ids) & excluded),
        "Dışlanan kullanım manifestinde yok",
    )
    check(
        "class_mapping_json",
        json.loads((bundle / "class_mapping.json").read_text()) == CLASS_MAPPING,
        "Sabit sınıf eşlemeleri",
    )
    check(
        "metadata_matches_inputs",
        all(
            r["task"] == byinput[r["sample_id"]]["task"]
            and r["dataset_id"] == byinput[r["sample_id"]]["dataset_id"]
            and r["relative_path"] == byinput[r["sample_id"]]["relative_path"]
            and r["class_name"] == byinput[r["sample_id"]]["class_name"]
            and r["sha256"] == byinput[r["sample_id"]]["sha256"]
            for r in manifest
        ),
        "ID/task/dataset/yol/sınıf/hash değiştirilmedi",
    )
    check(
        "every_class_every_split",
        all(
            any(
                r["task"] == task and r["class_name"] == cls and r["split"] == part
                for r in manifest
            )
            for task in CLASS_MAPPING
            for cls in CLASS_MAPPING[task]
            for part in SPLITS
        ),
        "7sınıf ×3bölüm dolu",
    )
    group_parts = defaultdict(set)
    byte_parts = defaultdict(set)
    pixel_parts = defaultdict(set)
    for r in manifest:
        group_parts[(r["task"], r["group_id"])].add(r["split"])
        byte_parts[r["sha256"]].add(r["split"])
        cached = byinput[r["sample_id"]]["pixel_sha256"]
        pixel_parts[cached].add(r["split"])
    check(
        "groups_not_crossing_splits",
        all(len(v) == 1 for v in group_parts.values()),
        f"{len(group_parts)}aktif grup tek bölümde",
    )
    check(
        "exact_file_duplicates_not_crossing",
        all(len(v) == 1 for v in byte_parts.values()),
        "Dosya SHA256 grupları; dosyalar aşağıda yeniden doğrulanır",
    )
    check(
        "exact_rgb_duplicates_not_crossing",
        all(len(v) == 1 for v in pixel_parts.values()),
        "İlk aşamanın RGB piksel hashleri, değişmeyen dosya SHA256 ile bağlı; yeni pHash hesabı yok",
    )
    decisions = json.loads((bundle / "working_decisions.json").read_text())
    merged = set(decisions["ambon_merged_members"])
    prior = set(decisions["ambon_previous_group_ids"])
    check(
        "ambon_entire_prior_groups",
        len(prior) == 2
        and merged
        == {
            r["sample_id"]
            for r in inventory
            if r["task"] == "ripeness" and r["candidate_group_id"] in prior
        }
        and len(merged) == 20,
        "Önceki16+4üyenin TAMAMI",
    )
    check(
        "ambon_one_group_one_split",
        len({byid[s]["group_id"] for s in merged}) == 1
        and len({byid[s]["split"] for s in merged}) == 1
        and next(iter({byid[s]["group_id"] for s in merged}))
        == decisions["ambon_merged_group_id"],
        "20üye aynı yeni grup ve bölümde",
    )
    check(
        "preserve_other_groups",
        all(
            r["group_id"] == byinput[r["sample_id"]]["candidate_group_id"]
            for r in manifest
            if r["sample_id"] not in merged
        ),
        "Ambon birleşimi dışında grup değişikliği yok",
    )
    check(
        "new_group_counts",
        Counter(task for task, gid in group_parts)
        == {"ripeness": 162, "quality": 1011},
        "Olgunluk162,kalite1011",
    )
    bypath = {r["relative_path"]: r for r in manifest}
    qa, qb = [
        bypath[p]
        for p in ["kalite/Class_A/image_276.jpg", "kalite/Class_B/image_152.jpg"]
    ]
    check(
        "special_quality_pair_preserved",
        qa["group_id"] == qb["group_id"]
        and qa["split"] == qb["split"]
        and qa["class_name"] == "Class_A"
        and qb["class_name"] == "Class_B",
        "Etiketleri korundu, ortak grupta",
    )
    ra, rb = [
        bypath[p]
        for p in [
            "olgunluk/Half_Ripe/Raja_Half_Ripe_Bottom_0005.jpg",
            "olgunluk/Half_Ripe/Raja_Half_Ripe_Left_0005.jpg",
        ]
    ]
    check(
        "raja5_preserved",
        ra["group_id"] == rb["group_id"] and ra["split"] == rb["split"],
        "Mevcut ortak grup korundu",
    )
    check(
        "group_catalog_exact",
        len(groups) == len(group_parts)
        and all(
            set(g["member_sample_ids"].split(";"))
            == {
                r["sample_id"]
                for r in manifest
                if r["task"] == g["task"] and r["group_id"] == g["group_id"]
            }
            and int(g["size"]) == len(g["member_sample_ids"].split(";"))
            and {
                r["split"]
                for r in manifest
                if r["sample_id"] in g["member_sample_ids"].split(";")
            }
            == {g["split"]}
            for g in groups
        ),
        "Grup üye ve bölüm katalogları manifestle aynı",
    )
    linmap = {r["sample_id"]: r for r in lineage}
    check(
        "lineage_exact_once",
        len(lineage) == len(linmap) == len(manifest) and set(linmap) == set(ids),
        "Tüm aktif dosyalar için tek köken kaydı",
    )
    check(
        "identity_lineage",
        all(
            linmap[s]["source_relative_path"]
            == byid[s]["relative_path"]
            == linmap[s]["relative_path"]
            and linmap[s]["source_sha256"] == byid[s]["sha256"] == linmap[s]["sha256"]
            and linmap[s]["task"] == byid[s]["task"]
            and linmap[s]["dataset_id"] == byid[s]["dataset_id"]
            and linmap[s]["transform_id"] == TRANSFORM_ID
            for s in ids
        ),
        "Kaynak=veri kökündeki değişmeyen JPEG; dönüşüm yok",
    )
    exmap = {r["sample_id"]: r for r in exc}
    check(
        "exclusion_reason_and_relations",
        all(
            r["reason"] == "conflicting_labels_exact_file_and_rgb_duplicate"
            and r["related_sample_ids"] in excluded
            and exmap[r["related_sample_ids"]]["related_sample_ids"] == r["sample_id"]
            and r["source_sha256"]
            == byinput[r["sample_id"]]["sha256"]
            == exmap[r["related_sample_ids"]]["source_sha256"]
            and r["class_name"] != exmap[r["related_sample_ids"]]["class_name"]
            and r["source_relative_path"] == byinput[r["sample_id"]]["relative_path"]
            for r in exc
        ),
        "38çift; karşılıklı ilişkiler ve kaynak hashleri",
    )
    digest = sha_file(bundle / "manifest.csv")
    expected = (bundle / "manifest.sha256").read_text().split()[0]
    check("manifest_file_sha256", digest == expected, digest)
    checked_files = 0
    if verify_files:
        errors = []
        for r in inventory:
            try:
                p = safe_path(data_root, r["relative_path"])
                if not p.is_file():
                    errors.append(r["relative_path"] + ":missing")
                    continue
                if sha_file(p) != r["sha256"]:
                    errors.append(r["relative_path"] + ":sha256_mismatch")
                checked_files += 1
            except (OSError, ValueError) as e:
                errors.append(r["relative_path"] + ":" + str(e))
        check(
            "files_exist_and_sha256",
            not errors and checked_files == 3163,
            {
                "checked_all": checked_files,
                "active": 3087,
                "excluded_retained": 76,
                "errors": errors,
            },
        )
    maxdev = {
        task: max(
            abs(float(r["deviation_percentage_points"]))
            for r in read_csv(bundle / "split_distribution.csv")
            if r["task"] == task and r["class_name"] != "ALL"
        )
        for task in CLASS_MAPPING
    }
    return {
        "status": "PASS",
        "checks": checks,
        "check_count": len(checks),
        "active_images": len(manifest),
        "excluded_images_retained": len(exc),
        "active_group_counts": {"ripeness": 162, "quality": 1011},
        "sha256_verified_files": checked_files,
        "cached_pixel_hashes_checked": len(manifest),
        "pixel_hash_method": "Reuse stage1 RGB hash only after source byte SHA256 matches; RGB decode hashes not recomputed",
        "max_class_ratio_deviation_percentage_points": maxdev,
        "manifest_sha256": digest,
        "python": platform.python_version(),
        "verify_files": verify_files,
        "risk_fully_eliminated_claim": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=HERE)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    try:
        report = validate_candidate(a.bundle, a.data_root)
    except Exception as e:
        report = {"status": "FAIL", "error": str(e)}
        with a.report.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        raise
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "checks"},
            ensure_ascii=False,
            indent=2,
        )
    )
