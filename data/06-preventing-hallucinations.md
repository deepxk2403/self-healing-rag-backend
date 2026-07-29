# Preventing Hallucinations with Citations

A hallucination is when a language model produces a confident but false statement. In a
question-answering system this is dangerous because the answer looks authoritative even
when it is wrong. RAG reduces hallucinations by grounding answers in retrieved documents,
and citation enforcement takes that a step further.

## Grounding the answer

The first defense is to instruct the model to answer only from the retrieved context and
to say clearly when the answer is not present. If the documents do not contain the
information, a well-designed system replies that it cannot find the answer rather than
inventing one. This refusal behavior is a feature, not a failure — it keeps the system
trustworthy.

## Enforcing citations

The second defense is to require citations. The retrieved passages are numbered, and the
prompt instructs the model to attach a citation such as [1] or [2] to every factual
claim, pointing to the source that supports it. This makes each statement traceable back
to a document, so a reader can verify it.

## Validating the output

Finally, the system can validate the generated answer. If an answer contains no
citations at all, that is a signal it may not be grounded in the sources, and it can be
flagged as a possible hallucination. Together, grounding, citation enforcement, and
output validation make answers both verifiable and safe, which is essential for any
system that people are meant to trust.
