import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def extract_records(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    for article in payload.get("data", []):
        for para in article.get("paragraphs", []):
            for qa in para.get("qas", []):
                qid = str(qa.get("id", "")).strip()
                question = str(qa.get("question", "")).strip()
                answers = qa.get("answers", []) or []
                if not question or not answers:
                    continue
                # Pick the first labeled answer as reference.
                answer_text = str((answers[0] or {}).get("text", "")).strip()
                if not answer_text:
                    continue
                records.append(
                    {
                        "id": qid or f"sample_{len(records) + 1}",
                        "question": question,
                        "reference_answer": answer_text,
                    }
                )
    return records


def write_jsonl(
    records: List[Dict[str, str]],
    output_path: Path,
    user_id: str,
    gold_source: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in records:
            row = {
                "id": r["id"],
                "question": r["question"],
                "reference_answer": r["reference_answer"],
                "keywords": [],
                "gold_sources": [gold_source] if gold_source else [],
                "user_id": user_id,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert SQuAD/CMRC/DRCD style JSON to eval JSONL used by eval_rag_benchmark.py"
    )
    p.add_argument("--input", required=True, help="Path to SQuAD-like JSON")
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument("--user-id", default="eval-user", help="user_id field for each sample")
    p.add_argument("--gold-source", default="", help="Optional fixed gold source name")
    p.add_argument("--max-samples", type=int, default=50, help="Max output samples")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    return p


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    records = extract_records(payload)
    if args.max_samples > 0 and len(records) > args.max_samples:
        random.seed(args.seed)
        records = random.sample(records, args.max_samples)

    write_jsonl(records, output_path, args.user_id, args.gold_source)
    print(f"converted={len(records)}")
    print(f"output={output_path.resolve()}")


if __name__ == "__main__":
    main()
