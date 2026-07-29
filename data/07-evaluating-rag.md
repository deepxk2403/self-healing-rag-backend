# Evaluating a RAG System

Building a RAG system is only half the job; you also need to measure how well it works.
A popular framework for this is RAGAS, which scores answers on several dimensions. The
four most common metrics split neatly into two groups: those that judge retrieval and
those that judge the generated answer.

## Retrieval metrics

Context precision measures whether the passages the system retrieved are actually
relevant to the question. If the system pulled in unrelated chunks, precision drops.

Context recall measures whether the retrieved passages contain everything needed to
answer the question, usually compared against a reference answer. Low recall means the
system missed important information.

## Generation metrics

Faithfulness measures whether the statements in the answer are supported by the retrieved
context. A faithful answer makes no claims that the sources do not back up, which is how
this metric catches hallucinations.

Answer relevancy measures whether the answer actually addresses the question that was
asked, rather than drifting off topic.

## Why evaluation matters

These metrics turn a vague sense of "the answers seem good" into concrete numbers you can
track over time and compare between design choices. They also help diagnose failures: if
retrieval metrics are low but faithfulness is high, the problem is in retrieval, not in
the model. Measuring quality this way is what separates a demo from a system you can
improve with confidence.
