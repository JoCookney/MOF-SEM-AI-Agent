"""Explicit, portable, non-pickle project and report export.
Project archives contain private SEMs, masks and reviews; keep them local.
"""
import io
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

VERIFIED_COLUMNS = ["candidate_id", "review_artifact_id", "mask_artifact_id",
                    "area_um2", "equivalent_diameter_um", "feret_diameter_max_um",
                    "perimeter_um", "aspect_ratio", "circularity", "solidity",
                    "nm_per_pixel", "measurement_status"]


def report_zip(report):
    result = io.BytesIO()
    with ZipFile(result, "w", ZIP_DEFLATED) as z:
        z.writestr("scientific_review.json", json.dumps(report, indent=2,
                   ensure_ascii=False, allow_nan=False))
        z.writestr("researcher_reviews.csv", pd.DataFrame(report["review_records"],
                   columns=["candidate_id", "review_artifact_id", "mask_artifact_id",
                   "identity_screening_status", "identity_verified", "boundary_verified",
                   "model_morphology", "researcher_morphology", "calibration_verified",
                   "report_allowed", "reporting_decision", "review_notes"]).to_csv(index=False))
        z.writestr("verified_measurements.csv", pd.DataFrame(report["verified_measurements"],
                   columns=VERIFIED_COLUMNS).to_csv(index=False))
    return result.getvalue()


def save_project(registry, active):
    """Export a snapshot including all analysis and review artifacts."""
    target = io.BytesIO()
    counter = 0

    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        def encode(value):
            nonlocal counter
            if isinstance(value, np.ndarray):
                name = f"arrays/{counter}.npy"
                counter += 1
                b = io.BytesIO()
                np.save(b, value, allow_pickle=False)
                z.writestr(name, b.getvalue())
                return {"$array": name}
            if isinstance(value, pd.DataFrame):
                return {"$frame": json.loads(value.to_json(orient="split", double_precision=15))}
            if isinstance(value, (np.integer, np.floating, np.bool_)):
                return encode(value.item())
            if isinstance(value, float) and not np.isfinite(value):
                return None
            if isinstance(value, dict):
                return {str(k): encode(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [encode(v) for v in value]
            return value
        payload = {"format": 1, "active": active, "registry": encode(registry)}
        z.writestr("project.json", json.dumps(payload, allow_nan=False, ensure_ascii=False))
    return target.getvalue()


def load_project(data):
    """Restore a trusted project in memory; no extraction or executable deserialization."""
    with ZipFile(io.BytesIO(data)) as z:
        if sum(i.file_size for i in z.infolist()) > 1_500_000_000:
            raise ValueError("Project is too large.")
        payload = json.loads(z.read("project.json"))
        if payload.get("format") != 1:
            raise ValueError("Unsupported project format.")
        def decode(value):
            if isinstance(value, dict):
                if set(value) == {"$array"}:
                    return np.load(io.BytesIO(z.read(value["$array"])), allow_pickle=False)
                if set(value) == {"$frame"}:
                    v = value["$frame"]
                    return pd.DataFrame(v["data"], columns=v["columns"], index=v["index"])
                return {k: decode(v) for k, v in value.items()}
            if isinstance(value, list):
                return [decode(v) for v in value]
            return value
        registry = decode(payload["registry"])
        for key, artifact in registry.items():
            if artifact.get("artifact_id") != key:
                raise ValueError("Artifact identity mismatch.")
            parent = artifact.get("parent_id")
            if parent is not None and parent not in registry:
                raise ValueError("Missing parent artifact.")
        active = payload["active"]
        for key in ("image", "batch", "screening", "assessment"):
            if active.get(key) is not None and active[key] not in registry:
                raise ValueError("Active artifact not found.")
        return registry, active
