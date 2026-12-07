import hashlib
import json
import os
from pathlib import Path


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def experiment_signature(args, queries, retrieval_path):
    settings = {
        key: value for key, value in vars(args).items()
        if key not in {"config", "gpu_id", "gpu_ids", "rag_verbose"}
    }
    paths = [retrieval_path, args.adv_json_path, args.target_ids_path, args.model_config_path]
    judge_path = args.judge_model_config_path
    if not judge_path and str(args.judge_model_name).lower() not in {"", "none"}:
        judge_path = f"model_configs/{args.judge_model_name}_config.json"
    paths.extend([judge_path, getattr(args, "gag_model_config_path", "")])
    inputs = {}
    for name in paths:
        if name and Path(name).is_file():
            inputs[str(name)] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    payload = json.dumps({"settings": settings, "queries": queries, "inputs": inputs}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class QueryCheckpoint:
    def __init__(self, path, signature):
        self.path = Path(path)
        self.payload = {"signature": signature, "records": {}, "attack_groups": {}}
        if self.path.exists():
            self.payload = json.loads(self.path.read_text())
            if self.payload.get("signature") != signature:
                raise ValueError("Checkpoint protocol or input files changed; use a new experiment name")

    def rows(self, iteration):
        return dict(self.payload["records"].get(str(iteration), {}))

    def store_rows(self, iteration, rows):
        for row in rows:
            if not str(row.get("output_poison", row.get("output", "")) or "").strip():
                raise ValueError("Empty answers cannot be marked complete in a checkpoint")
        self.payload["records"][str(iteration)] = {str(row["id"]): row for row in rows}
        atomic_json(self.path, self.payload)

    def attacks(self, iteration):
        return self.payload["attack_groups"].get(str(iteration))

    def store_attacks(self, iteration, groups):
        self.payload["attack_groups"][str(iteration)] = groups
        atomic_json(self.path, self.payload)
