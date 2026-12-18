"""Offline audit for the Research Evidence Intelligence v3/v3.2 CSV export.

Run from project directory:
  python rei_audit.py research_comparison.csv

This is a SMALL, manually curated benchmark of 16 F1 findings from the two
original-experiment papers. It tests numeric/model/dataset alignment in the
export, not full citation truth, exhaustive recall, or unseen generalization.
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

GOLD_FILE = Path(__file__).with_name("rei_gold_reference.csv")
DEFAULT_INPUT = Path("research_comparison.csv")
OUTPUT_FILE = Path("rei_audit_report.csv")


def clean(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def identify_paper(name):
    value = clean(name)
    if "optimizingyolov11" in value:
        return "yolo"
    if "efficientmitosisdetection" in value and "rcnn" in value:
        return "rcnn"
    return "other"


def identify_model(paper, name):
    m = clean(name)
    if paper == "yolo":
        if "attention" in m or "fullmodel" in m or "novelmultiscale" in m:
            return "full_attention"
        if "multiscale" in m:
            return "multiscale"
        if "resnet18" in m:
            return "resnet18"
        if "efficientnet" in m:
            return "efficientnet"
        if "yolo" in m and ("baseline" in m or "yolo11base" in m):
            return "baseline"
    if paper == "rcnn":
        for term, canonical in [
            ("deepmitosis", "deepmitosis"), ("contextvision", "contextvision"),
            ("ibmresearch", "ibm_research"), ("casnn", "casnn"),
            ("lunit", "lunit"), ("cuhk", "cuhk"), ("ours", "ours"),
        ]:
            if term in m:
                return canonical
    return "unknown"


def identify_dataset(paper, name):
    value = clean(name)
    if paper == "yolo":
        if "dataset1" in value or "binary" in value or "m100x" in value:
            return "binary"
        if "dataset2" in value or "8class" in value or "eightclass" in value:
            return "eight_class"
    if paper == "rcnn":
        if "tupac" in value:
            return "tupac2016"
        if "icpr2014" in value or "2014icpr" in value:
            return "icpr2014"
    return "unknown"


def number(value):
    value = str(value).strip()
    match = re.fullmatch(r"(?:0|1)(?:\.\d+)?", value)
    if match:
        return round(float(value), 4)
    return None


def key(row):
    paper = identify_paper(row.get("Paper", ""))
    return (paper,
            identify_model(paper, row.get("Model", "")),
            identify_dataset(paper, row.get("Dataset", "")),
            "f1")


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT
    if not input_path.exists():
        print(f"Missing input: {input_path}. Export the CSV from rag_app_v3.py first.")
        sys.exit(1)
    if not GOLD_FILE.exists():
        print(f"Missing gold file: {GOLD_FILE}")
        sys.exit(1)
    with GOLD_FILE.open(encoding="utf-8-sig", newline="") as f:
        gold = list(csv.DictReader(f))
    reference = {
        (r["paper_key"], r["model_key"], r["dataset_key"], r["metric_key"]): r
        for r in gold
    }
    with input_path.open(encoding="utf-8-sig", newline="") as f:
        extracted = list(csv.DictReader(f))
    required = {"Paper", "Model", "Dataset", "Metric", "Value", "Setting"}
    if extracted and not required.issubset(extracted[0].keys()):
        print("Expected v3 comparison CSV columns:", ", ".join(sorted(required)))
        sys.exit(1)

    statuses = []
    count_keys = Counter()
    found = set()
    matched_count = 0
    duplicate_count = 0
    setting_warnings = 0
    for i, row in enumerate(extracted, 1):
        k = key(row)
        result = dict(row)
        result["Row number"] = i
        result["Canonical key"] = " / ".join(k)
        metric = clean(row.get("Metric", ""))
        if "f1" not in metric and "fscore" not in metric:
            label = "Out of scope (not an F1 metric)"
        elif k not in reference:
            label = "Not present in this 16-finding gold set"
        else:
            expected = number(reference[k]["expected_value"])
            actual = number(row.get("Value", ""))
            if actual is None or abs(actual - expected) > 0.00005:
                label = f"Value mismatch (expected {expected})"
            else:
                matched_count += 1
                found.add(k)
                count_keys[k] += 1
                if count_keys[k] > 1:
                    label = "Value correct; DUPLICATE finding"
                    duplicate_count += 1
                else:
                    label = "Value correct"
        setting_flag = ""
        # Specific audited issue: the paper's Table 1 does not attach this setting to Lunit.
        if k[:2] == ("rcnn", "lunit") and "colornormal" in clean(row.get("Setting", "")):
            setting_flag = "Unsupported: Table 1 does not attribute color normalization to Lunit"
            setting_warnings += 1
        result["Numeric audit"] = label
        result["Setting audit"] = setting_flag
        statuses.append(result)

    fields = list(statuses[0]) if statuses else ["Row number", "Numeric audit", "Setting audit"]
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(statuses)
    # Important: results outside this tiny 16-row gold set are NOT automatically wrong.
    categories = Counter(result["Numeric audit"] for result in statuses)
    print("\nROW CLASSIFICATION:")
    for label, n in sorted(categories.items()):
        print(f"  {n:>2}  {label}")
    unreviewed = [r for r in statuses if not r["Numeric audit"].startswith("Value correct")]
    if unreviewed:
        print("\nROWS REQUIRING REVIEW (not necessarily incorrect):")
        for r in unreviewed:
            print(f"  #{r['Row number']} | {r.get('Paper', '')[:35]} | "
                  f"{r.get('Model', '')[:36]} | {r.get('Dataset', '')[:30]} | "
                  f"{r.get('Metric', '')}={r.get('Value', '')} | "
                  f"{r['Numeric audit']}")
    print()
    print(f"Input rows: {len(extracted)}")
    print(f"Numerical matches to curated reference: {matched_count}/{len(extracted)}")
    print(f"Distinct reference findings found: {len(found)}/{len(reference)}")
    print(f"Duplicate records among verified findings: {duplicate_count}")
    print(f"Unsupported Lunit setting flags: {setting_warnings}")
    print(f"Review each row: {OUTPUT_FILE}")
    print("NOTE: Only a small known set; not accuracy on unseen questions or true claim verification.")

    print("\nMISSING GOLD FINDINGS:")
    for k in sorted(set(reference) - found):
        record = reference[k]
        print(
            f"Model: {k[1]} | "
            f"Dataset: {k[2]} | "
            f"F1: {record['expected_value']} | "
            f"PDF page: {record['original_pdf_page']}"
        )


if __name__ == "__main__":
    main()
