import argparse
import asyncio
import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.rag.rag_service import RagService  # noqa: E402
from app.utils.factory import chat_model  # noqa: E402
from langchain_ollama import ChatOllama  # noqa: E402


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    return "".join(re.findall(r"[a-z0-9\u4e00-\u9fff-]+", text))


def char_f1(prediction: str, reference: str) -> float:
    pred = list(normalize_text(prediction))
    ref = list(normalize_text(reference))
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0

    from collections import Counter

    pred_counter = Counter(pred)
    ref_counter = Counter(ref)
    common = sum((pred_counter & ref_counter).values())
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def keyword_recall(prediction: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    pred_norm = normalize_text(prediction)
    hits = 0
    total = 0
    for kw in keywords:
        kw_norm = normalize_text(kw)
        if not kw_norm:
            continue
        total += 1
        if kw_norm in pred_norm:
            hits += 1
    if total == 0:
        return 0.0
    return hits / total


def score_text(answer: str) -> str:
    text = (answer or "").strip()
    if text.startswith("[") and text.endswith("]"):
        return ""
    return text


def is_no_answer(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    t = normalize_text(text)
    no_answer_contains = [
        normalize_text("抱歉，我没有找到相关信息。"),
        normalize_text("抱歉，我没有找到相关信息"),
        normalize_text("未找到相关信息"),
        normalize_text("没有找到相关信息"),
        normalize_text("未知"),
    ]
    if any(mark and mark in t for mark in no_answer_contains):
        return True
    exact_markers = {"timeout", "error"}
    return t in exact_markers


def char_precision(prediction: str, support_text: str) -> float:
    pred = list(normalize_text(prediction))
    sup = list(normalize_text(support_text))
    if not pred:
        return 0.0
    if not sup:
        return 0.0
    from collections import Counter

    pred_counter = Counter(pred)
    sup_counter = Counter(sup)
    common = sum((pred_counter & sup_counter).values())
    return common / len(pred)


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0:
        return min(values)
    if q >= 100:
        return max(values)
    sorted_vals = sorted(values)
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def parse_list_field(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return [str(v).strip() for v in data if str(v).strip()]
        except Exception:
            pass

    parts = re.split(r"[;,|，；]+", text)
    return [p.strip() for p in parts if p.strip()]


def source_name_from_doc(doc: Any) -> str:
    meta = getattr(doc, "metadata", {}) or {}
    source = meta.get("original_filename") or meta.get("source") or ""
    return str(source).strip()


def extract_response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(item.get("text", ""))
            else:
                chunks.append(str(item))
        return "".join(chunks).strip()
    return str(content).strip()


_eval_chat_model = None


def get_eval_chat_model():
    global _eval_chat_model
    if _eval_chat_model is not None:
        return _eval_chat_model

    llm_type = os.getenv("LLM_TYPE", "OLLAMA").upper()
    if llm_type != "OLLAMA":
        _eval_chat_model = chat_model
        return _eval_chat_model

    model_name = os.getenv(
        "EVAL_CHAT_MODEL_NAME",
        os.getenv("OLLAMA_MODEL_NAME", os.getenv("OLLAMA_CHAT_MODEL_NAME", "qwen3.5:0.8b")),
    )
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    num_predict = int(os.getenv("EVAL_NUM_PREDICT", "96"))
    temperature = float(os.getenv("EVAL_TEMPERATURE", "0"))

    disable_reasoning = os.getenv("EVAL_DISABLE_REASONING", "true").lower() in {"1", "true", "yes", "on"}

    _eval_chat_model = ChatOllama(
        model=model_name,
        base_url=base_url,
        streaming=False,
        top_p=0.7,
        temperature=temperature,
        num_predict=num_predict,
        reasoning=not disable_reasoning,
    )
    return _eval_chat_model


def extractive_answer(question: str, contexts: List[str]) -> str:
    corpus = "\n".join(contexts)
    if not corpus.strip():
        return "未知"

    patterns = [
        r"[A-Z]{2,}(?:-[A-Z0-9]+)+",
        r"[A-Z]{2,}-\d{1,4}",
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d+\s*天\b",
        r"\b\d+\b",
    ]
    for p in patterns:
        m = re.search(p, corpus)
        if m:
            return m.group(0).replace(" ", "")

    # fallback: first short sentence
    sentence = re.split(r"[。.!?\n]", corpus)[0].strip()
    return sentence[:40] if sentence else "未知"


@dataclass
class EvalSample:
    sample_id: str
    question: str
    reference_answer: str
    user_id: str
    keywords: List[str]
    gold_sources: List[str]
    contexts: List[str]


async def run_baseline(question: str, inference_mode: str) -> str:
    if inference_mode == "extractive":
        return "未知"

    prompt = (
        "请基于常识直接回答，不使用外部检索。\n"
        f"问题：{question}\n"
        "要求：只输出答案，不要解释，控制在80字以内。"
    )
    response = await get_eval_chat_model().ainvoke(prompt)
    return extract_response_text(response)


async def run_rag_inline(
    question: str,
    contexts: List[str],
    inference_mode: str,
) -> Tuple[str, List[str], List[str]]:
    if inference_mode == "extractive":
        return extractive_answer(question, contexts), [], contexts

    if not contexts:
        return "抱歉，我没有找到相关信息。", [], []

    snippets = []
    for i, text in enumerate(contexts[:3], 1):
        snippets.append(f"[片段{i}] {text[:800]}")

    prompt = (
        "你是RAG问答助手。请严格依据给定片段回答，不要编造。\n"
        f"问题：{question}\n"
        "参考片段：\n"
        + "\n\n".join(snippets)
        + "\n\n要求：只输出最终答案，不要解释，控制在80字以内。"
    )
    response = await get_eval_chat_model().ainvoke(prompt)
    answer = extract_response_text(response)
    return answer, [], contexts


async def run_rag_direct_retrieval(
    question: str,
    user_id: str,
    collect_sources: bool,
    context_doc_limit: int,
    context_char_limit: int,
    inference_mode: str,
) -> Tuple[str, List[str], List[str]]:
    rag = RagService(user_id=user_id)
    rag.chat_model = get_eval_chat_model()
    rag.chain = rag._init_chain()

    if not user_id:
        return "抱歉，我没有找到相关信息。", [], []

    await rag.initialize_retriever(query=question)
    docs = await rag.retriever.ainvoke(question)

    retrieved_sources: List[str] = []
    if collect_sources:
        for doc in docs:
            name = source_name_from_doc(doc)
            if name:
                retrieved_sources.append(name)

    seen = set()
    ordered_sources = []
    for s in retrieved_sources:
        if s in seen:
            continue
        seen.add(s)
        ordered_sources.append(s)

    if not docs:
        return "抱歉，我没有找到相关信息。", ordered_sources, []

    contexts = []
    for doc in docs[: max(1, context_doc_limit)]:
        txt = (getattr(doc, "page_content", "") or "").strip()
        if txt:
            contexts.append(txt[: max(100, context_char_limit)])

    if inference_mode == "extractive":
        return extractive_answer(question, contexts), ordered_sources, contexts

    snippets = [f"[片段{i}] {c}" for i, c in enumerate(contexts, 1)]
    prompt = (
        "你是RAG问答助手。请严格依据给定片段回答，不要编造。\n"
        f"问题：{question}\n"
        "参考片段：\n"
        + "\n\n".join(snippets)
        + "\n\n要求：只输出最终答案，不要解释，控制在80字以内。"
    )
    response = await get_eval_chat_model().ainvoke(prompt)
    answer = extract_response_text(response)
    return answer, ordered_sources, contexts


def load_samples(path: Path, default_user_id: str) -> List[EvalSample]:
    samples: List[EvalSample] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            question = str(obj.get("question", "")).strip()
            reference_answer = str(obj.get("reference_answer", "")).strip()
            if not question or not reference_answer:
                raise ValueError(f"Invalid sample at line {i}: question/reference_answer is required")

            sample_id = str(obj.get("id") or f"sample_{i}")
            user_id = str(obj.get("user_id") or default_user_id).strip()
            keywords = parse_list_field(obj.get("keywords"))
            gold_sources = parse_list_field(obj.get("gold_sources"))
            contexts = parse_list_field(obj.get("contexts"))

            samples.append(
                EvalSample(
                    sample_id=sample_id,
                    question=question,
                    reference_answer=reference_answer,
                    user_id=user_id,
                    keywords=keywords,
                    gold_sources=gold_sources,
                    contexts=contexts,
                )
            )
    return samples


def retrieval_hit_at_k(retrieved_sources: List[str], gold_sources: List[str], k: int) -> Optional[float]:
    if not gold_sources:
        return None

    gold_norm = {normalize_text(s) for s in gold_sources if normalize_text(s)}
    topk = retrieved_sources[:k]
    for src in topk:
        if normalize_text(src) in gold_norm:
            return 1.0
    return 0.0


def retrieval_mrr_at_k(retrieved_sources: List[str], gold_sources: List[str], k: int) -> Optional[float]:
    if not gold_sources:
        return None
    gold_norm = {normalize_text(s) for s in gold_sources if normalize_text(s)}
    topk = retrieved_sources[:k]
    for i, src in enumerate(topk, 1):
        if normalize_text(src) in gold_norm:
            return 1.0 / float(i)
    return 0.0


def retrieval_precision_at_k(retrieved_sources: List[str], gold_sources: List[str], k: int) -> Optional[float]:
    if not gold_sources:
        return None
    gold_norm = {normalize_text(s) for s in gold_sources if normalize_text(s)}
    topk = retrieved_sources[:k]
    if not topk:
        return 0.0
    hits = sum(1 for src in topk if normalize_text(src) in gold_norm)
    return hits / float(len(topk))


def retrieval_recall_at_k(retrieved_sources: List[str], gold_sources: List[str], k: int) -> Optional[float]:
    if not gold_sources:
        return None
    gold_norm = {normalize_text(s) for s in gold_sources if normalize_text(s)}
    if not gold_norm:
        return None
    topk = retrieved_sources[:k]
    hits = sum(1 for src in topk if normalize_text(src) in gold_norm)
    return hits / float(len(gold_norm))


async def evaluate(
    samples: List[EvalSample],
    retrieval_k: int,
    baseline_timeout_sec: float,
    rag_timeout_sec: float,
    rag_mode: str,
    context_doc_limit: int,
    context_char_limit: int,
    inference_mode: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for s in samples:
        t0 = time.perf_counter()
        baseline_error = ""
        try:
            baseline_answer = await asyncio.wait_for(run_baseline(s.question, inference_mode), timeout=baseline_timeout_sec)
        except asyncio.TimeoutError:
            baseline_answer = "[TIMEOUT]"
            baseline_error = f"baseline timeout>{baseline_timeout_sec}s"
        except Exception as e:
            baseline_answer = "[ERROR]"
            baseline_error = f"baseline error: {type(e).__name__}: {e}"
        baseline_latency = time.perf_counter() - t0

        t1 = time.perf_counter()
        rag_error = ""
        collect_sources = bool(s.gold_sources)
        try:
            if rag_mode == "inline":
                rag_call = run_rag_inline(s.question, s.contexts, inference_mode)
            else:
                rag_call = run_rag_direct_retrieval(
                    s.question,
                    s.user_id,
                    collect_sources=collect_sources,
                    context_doc_limit=context_doc_limit,
                    context_char_limit=context_char_limit,
                    inference_mode=inference_mode,
                )
            rag_answer, retrieved_sources, rag_contexts = await asyncio.wait_for(rag_call, timeout=rag_timeout_sec)
        except asyncio.TimeoutError:
            rag_answer, retrieved_sources, rag_contexts = "[TIMEOUT]", [], []
            rag_error = f"rag timeout>{rag_timeout_sec}s"
        except Exception as e:
            rag_answer, retrieved_sources, rag_contexts = "[ERROR]", [], []
            rag_error = f"rag error: {type(e).__name__}: {e}"
        rag_latency = time.perf_counter() - t1

        baseline_clean = score_text(baseline_answer)
        rag_clean = score_text(rag_answer)
        support_text = "\n".join(rag_contexts)
        rag_grounding = char_precision(rag_clean, support_text) if support_text else 0.0
        rag_hallucination = (
            1.0
            if (not is_no_answer(rag_clean) and not rag_error and rag_grounding < 0.2)
            else 0.0
        )

        row: Dict[str, Any] = {
            "id": s.sample_id,
            "question": s.question,
            "reference_answer": s.reference_answer,
            "keywords": s.keywords,
            "gold_sources": s.gold_sources,
            "contexts": s.contexts,
            "baseline_answer": baseline_answer,
            "rag_answer": rag_answer,
            "retrieved_sources": retrieved_sources,
            "rag_contexts": rag_contexts,
            "baseline_em": exact_match(baseline_clean, s.reference_answer),
            "rag_em": exact_match(rag_clean, s.reference_answer),
            "baseline_f1": char_f1(baseline_clean, s.reference_answer),
            "rag_f1": char_f1(rag_clean, s.reference_answer),
            "baseline_keyword_recall": keyword_recall(baseline_clean, s.keywords),
            "rag_keyword_recall": keyword_recall(rag_clean, s.keywords),
            "baseline_latency_sec": baseline_latency,
            "rag_latency_sec": rag_latency,
            "baseline_error": baseline_error,
            "rag_error": rag_error,
            "baseline_timeout": 1.0 if "timeout" in baseline_error else 0.0,
            "rag_timeout": 1.0 if "timeout" in rag_error else 0.0,
            "baseline_error_flag": 1.0 if baseline_error else 0.0,
            "rag_error_flag": 1.0 if rag_error else 0.0,
            "baseline_no_answer": 1.0 if is_no_answer(baseline_clean) else 0.0,
            "rag_no_answer": 1.0 if is_no_answer(rag_clean) else 0.0,
            "rag_grounding_score": rag_grounding,
            "rag_hallucination_flag": rag_hallucination,
        }

        row["rag_retrieval_hit_at_k"] = retrieval_hit_at_k(retrieved_sources, s.gold_sources, retrieval_k)
        row["rag_retrieval_mrr_at_k"] = retrieval_mrr_at_k(retrieved_sources, s.gold_sources, retrieval_k)
        row["rag_retrieval_precision_at_k"] = retrieval_precision_at_k(retrieved_sources, s.gold_sources, retrieval_k)
        row["rag_retrieval_recall_at_k"] = retrieval_recall_at_k(retrieved_sources, s.gold_sources, retrieval_k)
        rows.append(row)

    def avg(key: str) -> float:
        return sum(float(r[key]) for r in rows) / max(1, len(rows))

    def avg_optional(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        return sum(float(v) for v in vals) / len(vals)

    hit_rows = [r for r in rows if r.get("rag_retrieval_hit_at_k") is not None]
    baseline_latencies = [float(r["baseline_latency_sec"]) for r in rows]
    rag_latencies = [float(r["rag_latency_sec"]) for r in rows]

    summary: Dict[str, Any] = {
        "sample_count": len(rows),
        "retrieval_k": retrieval_k,
        "rag_mode": rag_mode,
        "inference_mode": inference_mode,
        "baseline": {
            "em": avg("baseline_em"),
            "f1": avg("baseline_f1"),
            "keyword_recall": avg("baseline_keyword_recall"),
            "latency_sec": avg("baseline_latency_sec"),
            "latency_p50_sec": percentile(baseline_latencies, 50),
            "latency_p95_sec": percentile(baseline_latencies, 95),
            "timeout_rate": avg("baseline_timeout"),
            "error_rate": avg("baseline_error_flag"),
            "no_answer_rate": avg("baseline_no_answer"),
        },
        "rag": {
            "em": avg("rag_em"),
            "f1": avg("rag_f1"),
            "keyword_recall": avg("rag_keyword_recall"),
            "latency_sec": avg("rag_latency_sec"),
            "latency_p50_sec": percentile(rag_latencies, 50),
            "latency_p95_sec": percentile(rag_latencies, 95),
            "timeout_rate": avg("rag_timeout"),
            "error_rate": avg("rag_error_flag"),
            "no_answer_rate": avg("rag_no_answer"),
            "grounding_score": avg("rag_grounding_score"),
            "hallucination_rate": avg("rag_hallucination_flag"),
            "retrieval_hit_at_k": avg_optional("rag_retrieval_hit_at_k"),
            "retrieval_mrr_at_k": avg_optional("rag_retrieval_mrr_at_k"),
            "retrieval_precision_at_k": avg_optional("rag_retrieval_precision_at_k"),
            "retrieval_recall_at_k": avg_optional("rag_retrieval_recall_at_k"),
            "retrieval_eval_count": len(hit_rows),
        },
    }

    summary["delta"] = {
        "em": summary["rag"]["em"] - summary["baseline"]["em"],
        "f1": summary["rag"]["f1"] - summary["baseline"]["f1"],
        "keyword_recall": summary["rag"]["keyword_recall"] - summary["baseline"]["keyword_recall"],
        "latency_sec": summary["rag"]["latency_sec"] - summary["baseline"]["latency_sec"],
        "latency_p95_sec": summary["rag"]["latency_p95_sec"] - summary["baseline"]["latency_p95_sec"],
        "no_answer_rate": summary["rag"]["no_answer_rate"] - summary["baseline"]["no_answer_rate"],
        "error_rate": summary["rag"]["error_rate"] - summary["baseline"]["error_rate"],
    }

    return rows, summary


def write_outputs(rows: List[Dict[str, Any]], summary: Dict[str, Any], output_prefix: Path) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    detail_jsonl = output_prefix.with_suffix(".detail.jsonl")
    summary_json = output_prefix.with_suffix(".summary.json")
    detail_csv = output_prefix.with_suffix(".detail.csv")

    with detail_jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if rows:
        fieldnames = list(rows[0].keys())
        with detail_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                csv_row = dict(row)
                csv_row["keywords"] = json.dumps(csv_row["keywords"], ensure_ascii=False)
                csv_row["gold_sources"] = json.dumps(csv_row["gold_sources"], ensure_ascii=False)
                csv_row["contexts"] = json.dumps(csv_row["contexts"], ensure_ascii=False)
                csv_row["retrieved_sources"] = json.dumps(csv_row["retrieved_sources"], ensure_ascii=False)
                csv_row["rag_contexts"] = json.dumps(csv_row["rag_contexts"], ensure_ascii=False)
                writer.writerow(csv_row)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate baseline LLM vs RAG on a labeled JSONL dataset.")
    p.add_argument("--input", required=True, help="Path to JSONL eval dataset")
    p.add_argument("--output-prefix", default="data/eval_result", help="Output prefix path")
    p.add_argument("--default-user-id", default="eval-user", help="Default user_id if sample has no user_id")
    p.add_argument("--retrieval-k", type=int, default=5, help="K for retrieval hit@k")
    p.add_argument("--baseline-timeout-sec", type=float, default=90.0, help="Per-sample timeout for baseline")
    p.add_argument("--rag-timeout-sec", type=float, default=90.0, help="Per-sample timeout for RAG")
    p.add_argument("--rag-mode", choices=["direct", "inline"], default="inline", help="RAG execution mode")
    p.add_argument("--context-doc-limit", type=int, default=2, help="Used in direct mode")
    p.add_argument("--context-char-limit", type=int, default=800, help="Used in direct mode")
    p.add_argument("--inference-mode", choices=["llm", "extractive"], default="extractive", help="Answer generation mode")
    return p


async def main_async(args: argparse.Namespace) -> None:
    input_path = (BACKEND_ROOT / args.input).resolve() if not Path(args.input).is_absolute() else Path(args.input)
    output_prefix = (BACKEND_ROOT / args.output_prefix).resolve() if not Path(args.output_prefix).is_absolute() else Path(args.output_prefix)

    samples = load_samples(input_path, default_user_id=args.default_user_id)
    rows, summary = await evaluate(
        samples,
        retrieval_k=max(1, args.retrieval_k),
        baseline_timeout_sec=max(1.0, args.baseline_timeout_sec),
        rag_timeout_sec=max(1.0, args.rag_timeout_sec),
        rag_mode=args.rag_mode,
        context_doc_limit=max(1, args.context_doc_limit),
        context_char_limit=max(100, args.context_char_limit),
        inference_mode=args.inference_mode,
    )
    write_outputs(rows, summary, output_prefix)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nDetail JSONL: {output_prefix.with_suffix('.detail.jsonl')}")
    print(f"Detail CSV:   {output_prefix.with_suffix('.detail.csv')}")
    print(f"Summary JSON: {output_prefix.with_suffix('.summary.json')}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
