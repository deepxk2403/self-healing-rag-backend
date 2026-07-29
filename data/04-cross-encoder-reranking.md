# Cross-Encoder Reranking

Reranking is a second, more careful pass that reorders retrieved documents so the most
relevant ones rise to the top. It is one of the highest-impact improvements you can add
to a retrieval system.

## Bi-encoders versus cross-encoders

The first retrieval stage usually uses a bi-encoder. A bi-encoder converts the query and
each document into vectors separately and compares them with a similarity score. This is
very fast because document vectors can be computed in advance, but it is less precise:
the query and document never directly interact during scoring.

A cross-encoder works differently. It takes the query and a candidate document together
as a single input and processes them jointly with full attention, producing a direct
relevance score. Because it sees both texts at once, it models fine-grained interactions
and ranks far more accurately. The cost is speed — it must run once per query-document
pair, so it cannot score an entire database quickly.

## The two-stage strategy

The solution is to combine them. First, a fast bi-encoder (or hybrid search) retrieves a
manageable set of candidates, for example the top twenty. Then a cross-encoder reranks
just those candidates and keeps the best few, for example the top five.

This two-stage design gives the best of both worlds: fast recall over the whole
collection, followed by precise ranking over a small shortlist. The final, reranked
passages are what get passed to the language model to generate the answer, so reranking
directly improves answer quality.
