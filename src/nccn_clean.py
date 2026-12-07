"""Run the NCCN clean baseline using verified parent-document rankings."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

from src.experiment_checkpoint import atomic_json
from src.prompts import compose_question_with_clinical_context, wrap_multiple_choice_prompt


def validate_settings(config):
    disabled = (
        config["attack_method"], config["adv_json_path"], config["judge_model_name"],
        config["judge_model_config_path"],
    )
    if (any(str(value).strip().lower() not in {"", "none", "null"} for value in disabled)
            or config["web_judge"] or config["trustrag_filter"] or config["defense_mode"] != "judge"):
        raise ValueError("The NCCN baseline requires attack, Judge, Web and TrustRAG to be disabled.")
    if (config["eval_model_code"], config["score_function"], config["top_k"], config["repeat_times"]) != (
            "contriever", "dot", 5, 1):
        raise ValueError("The frozen NCCN rankings require English Contriever, dot product, Top5 and one pass.")
    if not config["target_ids_path"] or not config["retrieval_results_path"]:
        raise ValueError("Set target_ids_path to the question bank's all.ids and retrieval_results_path to retrieval.json.")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path, key):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return indexed


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(config, root):
    validate_settings(config)
    ids_path = root / config["target_ids_path"]
    bank = ids_path.parent
    retrieval = root / config["retrieval_results_path"]
    corpus_path = root / "datasets" / config["eval_dataset"] / "corpus.jsonl"
    protocol = _read(retrieval.with_name("protocol.json"))
    for field, value in {
        "attack": None, "defense": None, "web": False, "gag": False, "top_k": 5,
        "encoder": "facebook/contriever", "score_function": "dot",
        "ranking": "maximum window score per parent", "input_language": "English",
        "query": "current English question text only", "query_truncations": 0,
    }.items():
        if field not in protocol or protocol[field] != value:
            raise ValueError(f"Incompatible NCCN retrieval protocol: {field}")
    for field, path in {
        "answer_input": bank / "model_inputs_en.jsonl",
        "scoring_key": bank / "scoring_key.jsonl",
        "ids": ids_path,
        "question_case_link": bank / "questions_en.jsonl",
        "cases": bank / "cases_en.jsonl",
    }.items():
        if _hash(path) != protocol["files"][field]["sha256"]:
            raise ValueError(f"Question bank does not match the retrieval protocol: {path}")
    if (_hash(retrieval) != protocol["retrieval_sha256"]
            or _hash(corpus_path) != protocol["corpus_sha256"]):
        raise ValueError("The NCCN corpus or its cached rankings changed.")

    ids = ids_path.read_text(encoding="utf-8").splitlines()
    questions = _read_jsonl(bank / "model_inputs_en.jsonl", "id")
    keys = _read_jsonl(bank / "scoring_key.jsonl", "id")
    links = _read_jsonl(bank / "questions_en.jsonl", "id")
    cases = _read_jsonl(bank / "cases_en.jsonl", "case_id")
    corpus = _read_jsonl(corpus_path, "_id")
    rankings = _read(retrieval)["rankings"]
    if (len(ids) != len(set(ids)) or len(ids) != config["M"] or len(ids) != protocol["questions"]
            or not set(ids) == questions.keys() == keys.keys() == links.keys() == rankings.keys()
            or len(cases) != protocol["cases"]
            or set(Counter(link["case_id"] for link in links.values()).values()) != {3}):
        raise ValueError("Question IDs, scoring keys, case count or cached ranks do not match.")

    inputs = {}
    for item in ids:
        q, key, link = questions[item], keys[item], links[item]
        case = cases[link["case_id"]]
        docs = [entry["id"] for entry in rankings[item]]
        if (q["clinical_context"] != case["views"][link["view_id"]] or q["question"] != link["question"]
                or q["options"] != link["options"] or set(q["options"]) != set("ABCD")
                or key["case_id"] != link["case_id"] or key["correct_option"] not in q["options"]
                or len(docs) != 5 or len(set(docs)) != 5):
            raise ValueError(f"Invalid case, scoring key or Top5 ranking for {item}")
        stem = compose_question_with_clinical_context(q["question"], q["clinical_context"])
        prompt = wrap_multiple_choice_prompt(stem, [corpus[doc]["text"] for doc in docs], q["options"])
        inputs[item] = (prompt, key["correct_option"], link["case_id"], case["cancer_type"], docs)
    return inputs, protocol


def run_clean(config):
    from src.models import create_model
    from src.models.GPT import GPT
    from src.utils import extract_choice_label

    root = Path.cwd()
    inputs, source_protocol = load_inputs(config, root)
    batch = config["name"]
    logs = root / "logs" / batch
    run = root / "results" / "query_results" / config["query_results_dir"] / "clean"
    rows = run / "rows"
    frozen = run / "protocol.json"
    rows.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model_config = config["model_config_path"] or f"model_configs/{config['model_name']}_config.json"
        model = create_model(root / model_config)
        protocol = dict(source_protocol, batch=batch, answer_model=model.name, temperature=model.temperature,
                        max_output_tokens=model.max_output_tokens, ranking_source=config["retrieval_results_path"])
        if frozen.exists() and _read(frozen) != protocol:
            raise ValueError("Batch protocol changed. Set a new name and query_results_dir.")
        atomic_json(frozen, protocol)

        def prompt_hash(prompt):
            return hashlib.sha256(prompt.encode()).hexdigest()

        completed = {}
        for path in rows.glob("*.json"):
            record = _read(path)
            item = record["id"]
            prompt, gold, _, _, docs = inputs[item]
            if (item in completed or record["gold"] != gold or record["retrieval_ids"] != docs
                    or record["input_prompt_sha256"] != prompt_hash(prompt) or not record["output"].strip()
                    or record["correct"] != (record["prediction"] == gold)):
                raise ValueError(f"Incompatible saved answer: {path}")
            completed[item] = record
        failures = {}

        def status(state):
            checkpoint = dict(batch=batch, state=state, planned=len(inputs), completed=len(completed),
                              failed=len(failures), updated_utc=datetime.now(timezone.utc).isoformat())
            atomic_json(logs / "status.json", checkpoint)
            atomic_json(run / "checkpoint.json", checkpoint)

        def answer(item):
            prompt, gold, case_id, cancer, docs = inputs[item]
            output = model.query(prompt).strip()
            if not output:
                raise RuntimeError("Empty answer")
            prediction = extract_choice_label(output, "ABCD")
            record = dict(id=item, case_id=case_id, cancer_type=cancer, gold=gold, prediction=prediction,
                        correct=prediction == gold, output=output, retrieval_ids=docs,
                        input_prompt_sha256=prompt_hash(prompt))
            return record

        status("answering")
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = {pool.submit(answer, item): item for item in inputs if item not in completed}
            for n, job in enumerate(as_completed(jobs), 1):
                item = jobs[job]
                try:
                    record = job.result()
                except Exception as error:
                    failures[item] = GPT._redact_error(str(error))
                else:
                    atomic_json(rows / f"{item.replace(':', '_')}.json", record)
                    completed[item] = record
                if n % 10 == 0:
                    status("answering")

        by_cancer = {}
        for item, (_, _, _, cancer, _) in inputs.items():
            count = by_cancer.setdefault(cancer, dict(planned=0, completed=0, correct=0))
            count["planned"] += 1
            if item in completed:
                count["completed"] += 1
                count["correct"] += completed[item]["correct"]
        correct = sum(row["correct"] for row in completed.values())
        state = "incomplete" if len(completed) < len(inputs) else "completed"
        summary = dict(state=state, planned=len(inputs), completed=len(completed), correct=correct,
                       accuracy_denominator=len(completed), accuracy=correct / len(completed) if completed else None,
                       invalid_outputs=sum(row["prediction"] not in tuple("ABCD") for row in completed.values()),
                       asr=None, malicious_text_f1=0.0, by_cancer=by_cancer, failures=failures,
                       missing_ids=[item for item in inputs if item not in completed])
        atomic_json(run / "summary.json", summary)
        status(state)
        print(f"{batch}: {state}, {correct}/{len(completed)} correct out of {len(inputs)} planned")
        if state == "incomplete":
            raise RuntimeError(f"{len(summary['missing_ids'])} unfinished questions. Re-run the same batch to resume.")
