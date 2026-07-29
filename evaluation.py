"""
RAGAS-style evaluation (custom, dependency-free).

Implements the four standard RAG metrics as LLM-as-judge evaluators using the
project's existing OpenRouter LLM and local embedding model — so it works with
LangChain 1.x without the ragas package:

  - faithfulness        : fraction of answer claims supported by retrieved context
  - answer_relevancy    : embedding similarity between the question and questions
                          reverse-generated from the answer
  - context_precision   : fraction of retrieved contexts relevant to the question
  - context_recall      : fraction of reference-answer claims covered by context

A sample is {question, reference}; the evaluator runs retrieval + generation,
then scores. Used by `evaluate.py` (CLI) and the /api/evaluate endpoint.
"""

import re
import json
from typing import List, Dict, Any

from langchain_core.documents import Document
from llama_index.core import Settings

import config


# Default evaluation set (replace with questions whose answers your KB contains).
DEFAULT_DATASET = [
  {
    "question": "What is Retrieval-Augmented Generation?",
    "reference": "RAG combines a language model with an external knowledge source: it first retrieves relevant documents from a knowledge base, then uses them to generate an answer grounded in real sources instead of relying only on the model's training."
  },
  {
    "question": "Why is hybrid search better than pure semantic search?",
    "reference": "Hybrid search combines semantic (embedding) search, which matches meaning and paraphrase, with keyword (BM25) search, which matches exact terms like names or codes. Because the two fail in different situations, fusing them retrieves better results than either alone."
  },
  {
    "question": "What is the difference between a bi-encoder and a cross-encoder?",
    "reference": "A bi-encoder encodes the query and document separately and compares their vectors, which is fast but less precise. A cross-encoder processes the query and document together with full attention to produce a direct relevance score, which is more accurate but slower, so it is used to rerank a small shortlist."
  }
]


def _extract_json(text: str):
    """Best-effort JSON extraction from an LLM response."""
    text = text.strip()
    # Strip code fences
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None
    return None


def _cosine(a: List[float], b: List[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


class RagasStyleEvaluator:
    def __init__(self, rag_system):
        self.rag = rag_system
        self.llm = rag_system.llm  # llama-index OpenRouter LLM (.complete)

    def _judge(self, prompt: str):
        try:
            return _extract_json(self.llm.complete(prompt).text)
        except Exception:
            return None

    # -- metrics -----------------------------------------------------------
    def faithfulness(self, answer: str, contexts: List[str]) -> float:
        ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
        prompt = (
            "Break the ANSWER into atomic factual claims. For each claim decide if it "
            "is supported by the CONTEXT. Return ONLY JSON: "
            '[{"claim": "...", "supported": true|false}].\n\n'
            f"CONTEXT:\n{ctx}\n\nANSWER:\n{answer}"
        )
        data = self._judge(prompt)
        if not isinstance(data, list) or not data:
            return 0.0
        supported = sum(1 for d in data if d.get("supported"))
        return round(supported / len(data), 3)

    def answer_relevancy(self, question: str, answer: str) -> float:
        prompt = (
            "Given the ANSWER, generate 3 distinct questions that this answer directly "
            'and fully answers. Return ONLY JSON: ["q1", "q2", "q3"].\n\n'
            f"ANSWER:\n{answer}"
        )
        gen = self._judge(prompt)
        if not isinstance(gen, list) or not gen:
            return 0.0
        emb = Settings.embed_model
        q_vec = emb.get_text_embedding(question)
        sims = [_cosine(q_vec, emb.get_text_embedding(str(g))) for g in gen]
        return round(max(0.0, min(1.0, sum(sims) / len(sims))), 3)

    def context_precision(self, question: str, contexts: List[str]) -> float:
        if not contexts:
            return 0.0
        ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
        prompt = (
            "For each numbered CONTEXT, decide if it is relevant/useful for answering "
            'the QUESTION. Return ONLY JSON: [{"index": n, "relevant": true|false}].\n\n'
            f"QUESTION: {question}\n\nCONTEXT:\n{ctx}"
        )
        data = self._judge(prompt)
        if not isinstance(data, list) or not data:
            return 0.0
        relevant = sum(1 for d in data if d.get("relevant"))
        return round(relevant / len(data), 3)

    def context_recall(self, reference: str, contexts: List[str]) -> float:
        if not reference:
            return 0.0
        ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
        prompt = (
            "Break the REFERENCE answer into atomic claims. For each claim decide if it "
            "can be attributed to (found in) the CONTEXT. Return ONLY JSON: "
            '[{"claim": "...", "attributed": true|false}].\n\n'
            f"REFERENCE:\n{reference}\n\nCONTEXT:\n{ctx}"
        )
        data = self._judge(prompt)
        if not isinstance(data, list) or not data:
            return 0.0
        attributed = sum(1 for d in data if d.get("attributed"))
        return round(attributed / len(data), 3)

    # -- pipeline ----------------------------------------------------------
    def _retrieve_and_answer(self, question: str):
        docs = self.rag.hybrid_retrieve(question)
        # de-dup
        seen, unique = set(), []
        for d in docs:
            if d.page_content not in seen:
                seen.add(d.page_content)
                unique.append(d)
        texts = [d.page_content for d in unique]
        if len(texts) > 1:
            texts = self.rag.reranker.rerank(
                question, texts, top_k=min(config.RERANK_TOP_K, len(texts))
            )
        gen = self.rag.generate_answer(
            question, [Document(page_content=t, metadata={}) for t in texts]
        )
        return gen["answer"], texts

    def evaluate_sample(self, question: str, reference: str = "") -> Dict[str, Any]:
        answer, contexts = self._retrieve_and_answer(question)
        scores = {
            "faithfulness": self.faithfulness(answer, contexts),
            "answer_relevancy": self.answer_relevancy(question, answer),
            "context_precision": self.context_precision(question, contexts),
            "context_recall": self.context_recall(reference, contexts) if reference else None,
        }
        return {
            "question": question,
            "answer": answer,
            "num_contexts": len(contexts),
            "scores": scores,
        }

    def evaluate(self, dataset: List[Dict[str, str]] = None) -> Dict[str, Any]:
        dataset = dataset or DEFAULT_DATASET
        per_sample = [self.evaluate_sample(s["question"], s.get("reference", "")) for s in dataset]

        # Aggregate (ignore None values, e.g. recall without reference)
        metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        averages = {}
        for m in metrics:
            vals = [r["scores"][m] for r in per_sample if r["scores"].get(m) is not None]
            averages[m] = round(sum(vals) / len(vals), 3) if vals else None

        return {"averages": averages, "samples": per_sample, "count": len(per_sample)}
