"""Model-free record validation shared by reporting and smoke tests."""

from pathlib import Path

from .protocol import read_json, sha256
from .safety import inside


def load_record(output, condition, entry, protocol_id):
    output = Path(output).resolve()
    path = output / "records" / condition / (entry["image_id"] + ".json")
    if not path.exists():
        return None
    record = read_json(path)
    if (record["protocol_id"] != protocol_id or record["condition"] != condition
            or record["image_id"] != entry["image_id"] or record["message"] != entry["message"]):
        raise ValueError("Incompatible record: " + str(path))
    png = inside(output / record["png"], output)
    if sha256(png) != record["png_sha256"]:
        raise ValueError("Published PNG changed: " + str(png))
    return record


def channel_path(output, condition, entry, channel):
    return Path(output) / "records" / "channel_measurements" / condition / entry["image_id"] / (channel + ".json")


def load_channel(output, condition, entry, protocol_id, channel, channels, backbones, publication):
    path = channel_path(output, condition, entry, channel)
    if not path.exists():
        return None
    record = read_json(path)
    count = channels["random_samples"] if channel in ("resize", "mixed") else 1
    if (record["protocol_id"] != protocol_id or record["condition"] != condition
            or record["image_id"] != entry["image_id"] or record["message"] != entry["message"]
            or record["channel"] != channel or record["png_sha256"] != publication["png_sha256"]
            or len(record["trials"]) != count
            or [row["trial"] for row in record["trials"]] != list(range(count))):
        raise ValueError("Incompatible/incomplete channel record: " + str(path))
    for row in record["trials"]:
        if (set(row["retrieval"]) != set(backbones) or "decoding" not in row
                or "quality" not in row or "parameters" not in row):
            raise ValueError("Missing channel backbone/measurement: " + str(path))
    return record


def retrieval_path(output, backbone):
    return Path(output) / "retrieval" / (backbone + ".json")


def load_retrieval(output, protocol, backbone, protocol_id, conditions):
    path = retrieval_path(output, backbone)
    if not path.exists():
        return None
    data = read_json(path)
    if (data["run_id"] != protocol_id or data["query_ids"] != protocol["query_ids"]
            or set(data["conditions"]) != set(conditions)
            or data.get("self_check_top1") != 1.0):
        raise ValueError("Incompatible retrieval record: " + str(path))
    by_id = {entry["image_id"]: entry for entry in protocol["manifest"]}
    for condition, rows in data["conditions"].items():
        if [row["image_id"] for row in rows] != protocol["query_ids"]:
            raise ValueError("Unpaired/missing retrieval rows: " + str(path))
        for row in rows:
            entry = by_id[row["image_id"]]
            publication = load_record(output, condition, entry, protocol_id)
            if publication is None or row.get("png_sha256") != publication["png_sha256"]:
                raise ValueError("Retrieval does not bind the saved publication: " + str(path))
    return data
