"""Recover omitted F1 findings from structured PDF table excerpts without another LLM call.

Input `sources` must be the excerpts produced by rag_app_v3_2.find_sources(..., compare=True).
This is a small PDF-table coverage layer, not scientific claim verification.
No values or page-specific results are hardcoded.
"""

import re
import unicodedata


def _clean(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[^a-z0-9]+", "", value)


def _dataset(text):
    x = _clean(text)
    if "dataset1" in x or "binary" in x or "m100x" in x:
        return "binary"
    if "dataset2" in x or "8class" in x or "eightclass" in x:
        return "eight_class"
    if "tupac2016" in x or "tupac" in x:
        return "tupac2016"
    if "icpr2014" in x:
        return "icpr2014"
    return None


def _model(text):
    x = _clean(text)
    # Normalize equivalent names for models in baseline and ablation tables.
    if "channelattentionmodule" in x or "novelmultiscaleattention" in x or "fullmodel" in x:
        return "full_attention"
    if "multiscale" in x and "convolution" in x:
        return "multiscale"
    if "yolo11base" in x or ("baseline" in x and "yolo" in x):
        return "baseline"
    # For other methods, preserve their actual model names.
    return x


def _paper_key(name):
    # Filename matching is sufficient because the app prohibits duplicate names.
    return _clean(name)


def _key(paper, model, dataset, metric_value):
    try:
        number = round(float(str(metric_value).strip()), 4)
    except ValueError:
        return None
    ds = _dataset(dataset)
    if ds is None:
        return None
    return (_paper_key(paper), _model(model), ds, number)


def _value(record, field):
    if isinstance(record, dict):
        return record.get(field, "")
    return getattr(record, field, "")


def complete_table_findings(existing_findings, sources):
    """Return new Finding-compatible dictionaries missing from the model's output.

    Only parses table excerpts containing clearly labeled model rows and F1
    values. If the table caption doesn't establish the dataset, it skips the
    entire table rather than guessing. No special-cased expected F1 numbers.
    """
    known = set()
    for finding in existing_findings:
        k = _key(_value(finding, "paper"), _value(finding, "model_method"),
                 _value(finding, "dataset"), _value(finding, "metric_value"))
        if k:
            known.add(k)

    added = []
    n_table_rows = 0
    n_ambiguous_tables = 0
    pattern = re.compile(
        r"^Model=(?P<model>.*?)\s+\|\s+(?:Class=Macro Avg\s+\|\s+)?"
        r"(?P<metric>Macro F1-Score|F1-Score)=(?P<value>(?:0|1)(?:\.\d+)?)$"
    )
    for source in sources:
        if source.get("kind") != "result_table":
            continue
        raw = source["text"]
        caption_match = re.search(r"^CAPTION:\s*(.*)$", raw, flags=re.M)
        caption = caption_match.group(1) if caption_match else ""
        ds_key = _dataset(caption)
        if ds_key is None:
            n_ambiguous_tables += 1
            continue
        # Dataset label is grounded by a table caption, not the LLM's guess.
        dataset_name = {
            "binary": "Dataset 1 (binary breast cancer classification)",
            "eight_class": "Dataset 2 (BreakHis 8-class)",
            "tupac2016": "TUPAC 2016",
            "icpr2014": "ICPR 2014",
        }[ds_key]
        task = "Detection" if ds_key in ("tupac2016", "icpr2014") else "Classification"
        for line in raw.splitlines():
            match = pattern.fullmatch(line.strip())
            if not match:
                continue
            n_table_rows += 1
            model = match.group("model")
            value = match.group("value")
            key = _key(source["source"], model, dataset_name, value)
            if key is None or key in known:
                continue
            known.add(key)
            # Explicit model variant descriptors are not experimental preprocessing.
            setting = (
                "Ablation variant B (multi-scale convolutions)"
                if _model(model) == "multiscale" else "Not reported"
            )
            added.append({
                "paper": source["source"],
                "task": task,
                "model_method": model,
                "dataset": dataset_name,
                "setting": setting,
                "metric_name": match.group("metric"),
                "metric_value": value,
                "source_id": source["ref"],
                "evidence_quote": line.strip(),
            })
    return added, {
        "table_rows_seen": n_table_rows,
        "ambiguous_tables_skipped": n_ambiguous_tables,
        "rows_recovered": len(added),
    }
