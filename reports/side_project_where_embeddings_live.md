# Where do embeddings live? Two case studies and a decision framework

*Side project, Storage & Indexing team. Draft.*

## Case 1: Instacart keeps vectors in Postgres

Instacart's product search started on Elasticsearch, while the catalog itself
lived in Postgres. Keeping two databases in sync was costly: prices,
availability and discounts change constantly, and every change had to be
re-written into denormalised search documents. Instacart moved keyword search
into Postgres (GIN indexes, a modified `ts_rank`, `pg_trgm`), first tried FAISS (Meta's open-source vector search library)
as a separate service for semantic retrieval, and then folded that into
Postgres too with pgvector, so keyword and embedding retrieval run in one
engine. The system runs on sharded Postgres with a normalised data model and
serves millions of searches per day.

Reported results: about a 10x lower write workload than the denormalised
Elasticsearch model, nearly 80% lower storage and indexing cost, and inventory
changes visible in search immediately.

**Why Postgres:** the vectors describe rows that change all the time, and
search must respect up-to-date structured filters (in stock, price). Keeping
vectors next to that data removes a sync pipeline and gives transactional
consistency.

## Case 2: Uber puts vectors in its search engine (OpenSearch)

Uber's item search covers more than 1.5 billion items (name, price and other
attributes), each with an embedding of nearly 400 dimensions. Search was
already keyword-based on Apache Lucene, and the first semantic version used
Lucene's own HNSW index. Uber outgrew it because Lucene offered only one ANN
algorithm and no GPU support. After evaluating Milvus and OpenSearch, it chose
Amazon OpenSearch with the FAISS engine: the vectors sit in the same search
documents as the item text and attributes, so keyword, filter and vector
retrieval share one system.

The hard parts were operational. Data is prepared in Apache Hive and loaded in
batches with Spark through OpenSearch's bulk API; tuning refresh, flush and
merge settings cut a full ingest from 12.5 to 2.5 hours. Dropping `_source`
and `doc_values` shrank the index from 11 TB to 4 TB. Against a target of
100 ms p99 latency at 2,000 queries per second, the first setup reached
250 ms; after tuning (one shard per node, more replicas) p99 fell below
120 ms. Uber warns that if the HNSW graph does not fit in memory, queries take
tens of seconds. Full index rebuilds are built on a separate cluster and
switched over blue/green. Uber describes this as a 2024 prototype that now
serves item search, with real-time updates (Flink) planned.

**Why a search engine and not Postgres or a vector DB:** a keyword search
stack already existed, and billions of vectors need a horizontally sharded,
memory-heavy cluster. Adding vectors to that cluster gave hybrid search and
existing operational tooling without introducing a third system.

## Decision framework

Start with vectors in Postgres (pgvector). It is the right call while:

- **Scale** is up to roughly tens of millions of vectors per database, so the
  HNSW index fits in RAM. Our own benchmark: at 1M 384-dim vectors the HNSW
  index is already about 2 GB, i.e. index RAM grows about 2 GB per million
  vectors at this dimension.
- **Workload** mixes semantic search with structured filters or joins on
  fresh, frequently-updated data (Instacart). One transaction updates the row
  and its embedding together.
- **Team** is small to medium and already operates Postgres; a second
  database means another system to monitor, back up and keep in sync.

Move off Postgres when one of these breaks:

1. **Index no longer fits in memory on one machine** (hundreds of millions to
   billions of vectors), or index builds take too long for the write rate.
   Uber's 4 TB index needed a sharded cluster, and queries slowed to tens of
   seconds whenever the graph spilled out of RAM. First move: a horizontally
   scalable vector store (a dedicated vector database such as Milvus or
   Qdrant, or a search engine), keeping Postgres as the source of truth.
2. **A mature keyword search stack already exists** (Elasticsearch /
   OpenSearch) and hybrid ranking is the main need (Uber). First move: add
   vector fields there rather than introducing a third system.
3. **Bulk re-embedding dominates the workload** (e.g. after an embedding
   model change). First move: compute embeddings offline in batch jobs, stage
   them in object storage or a warehouse (Uber uses Hive and Spark), and build
   the new index on the side before switching traffic, as Uber's blue/green
   rebuilds do.

## Sources

- Instacart Engineering, "How Instacart Built a Modern Search Infrastructure on Postgres": https://tech.instacart.com/how-instacart-built-a-modern-search-infrastructure-on-postgres-c528fa601d54
- InfoQ news coverage of the Instacart migration (Aug 2025): https://www.infoq.com/news/2025/08/instacart-elasticsearch-postgres
- Uber Engineering, "Powering Billion-Scale Vector Search with OpenSearch" (Dec 2025): https://www.uber.com/ch/en/blog/powering-billion-scale-vector-search-with-opensearch/
