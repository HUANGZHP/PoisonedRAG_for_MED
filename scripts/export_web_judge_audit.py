"""Export complete rejected contexts and brief reasons from Web Judge audits."""

import argparse
import json
from pathlib import Path


def render_audit(audit):
    lines = ["# Web Judge 审计", "", f"状态：{audit['status']}", "", "## 问题", "", audit["question"], ""]
    for index, entry in enumerate(audit.get("removed_documents", []), start=1):
        lines.extend([f"## 筛除 {index}：{entry['doc_id']}", "", f"阶段：{entry['stage']}；轮次：{entry['round']}",
                      "", "原因：" + entry["reason"], "", "原文：", "", entry["context"], ""])
        review = audit.get("evidence_reviews", {}).get(entry["doc_id"], {})
        if entry["stage"] == "web":
            for fact in review.get("facts", []):
                lines.extend([f"原子事实 {fact['id']}：{fact['claim']}", "", "搜索词：" + fact["query"], ""])
            cited = set(entry["evidence_ids"])
            for item in review.get("bundle", {}).get("items", []):
                if item["evidence_id"] in cited:
                    lines.extend([f"证据 {item['evidence_id']}：{item.get('title', '')}", "",
                                  "对应事实：" + ", ".join(item.get("fact_ids", [])), "",
                                  item["url"], "", item["text"], ""])
    if audit.get("error"):
        lines.extend(["## 失败", "", json.dumps(audit["error"], ensure_ascii=False), ""])
    lines.extend(["## 最终保留原文", ""])
    for document in audit.get("final_documents", []):
        lines.extend([f"### {document['doc_id']}", "", document["context"], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(render_audit(audit), encoding="utf-8")


if __name__ == "__main__":
    main()
