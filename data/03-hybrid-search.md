# Hybrid Search: Combining Semantic and Keyword Retrieval

Hybrid search combines two different ways of finding relevant text: semantic search and
keyword search. Each has strengths the other lacks, and together they retrieve better
results than either alone.

## The two halves

Semantic search uses embeddings to match meaning. It is excellent at understanding
paraphrase and related concepts, so a question phrased differently from the source text
can still find the right passage. Its weakness is exact terms — specific product codes,
names, identifiers, or rare words — which may not be well represented by meaning alone.

Keyword search, often implemented with the BM25 algorithm, matches the actual words in
the text. It reliably finds exact terms and rare tokens, but it misses documents that
express the same idea in different words.

## Why combine them

Because the two methods fail in different situations, fusing their results covers more
cases. Semantic search catches the meaning; keyword search catches the exact terms.
A hybrid system runs both searches and merges the results, so a query about a specific
error code will surface the document containing that code, while a conceptual question
still benefits from meaning-based matching.

## How it is implemented

A vector database such as Qdrant can store both a dense vector (the embedding) and a
sparse vector (the BM25 representation) for each chunk in the same collection. At query
time it searches both and fuses the scores into a single ranked list. In practice,
hybrid search consistently outperforms pure semantic search, which is why it is a common
choice for production retrieval systems.
