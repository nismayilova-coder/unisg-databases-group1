# Where do embeddings live? Two case studies and a decision framework

*Side project, Storage & Indexing team. Draft.*

## Case 1: Instacart keeps vectors in Postgres

Instacart's product search started on Elasticsearch, while the catalog itself
lived in Postgres. Keeping two databases in sync was costly: prices,
availability and discounts change constantly, and every change had to be
re-written into denormalised search documents. Instacart moved keyword search
into Postgres (GIN indexes, a modified `ts_rank`, `pg_trgm`), first tried FAISS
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

## Case 2: Notion moved vectors to a dedicated, object-storage-backed engine

Notion AI search embeds every workspace's pages: a multi-billion-object
workload. It started (Nov 2023) on a dedicated vector database with
provisioned "pod" clusters sharded by workspace, adding new cluster
"generations" whenever capacity ran out. In May 2024 it moved to a serverless
tier that separates storage from compute (about 50% cost cut). In late 2024 to
Jan 2025 it migrated everything to turbopuffer, a vector engine built on object
storage where each workspace is its own namespace, which removed sharding and
generation routing. That cut search engine spend by 60% and improved p50 query
latency from 70-100 ms to 50-70 ms. Embeddings are produced by Spark (later
Ray) batch jobs that hand data off through S3, plus Kafka consumers for
near-real-time page edits.

**Why not Postgres:** billions of vectors split across millions of
independent tenants, a write-heavy re-embedding pipeline, and cost dominating
the decision. Object storage holds the bulk data cheaply; compute is only paid
for when a namespace is queried.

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

1. **Index no longer fits in memory** (hundreds of millions to billions of
   vectors), or index builds and rebuilds take too long for the write rate.
   First move: a dedicated vector database (Qdrant, Milvus, Pinecone,
   turbopuffer), keeping Postgres as the source of truth.
2. **Massively multi-tenant, cost-driven workloads** (Notion): many small
   independent indexes, mostly cold. First move: an object-storage-backed
   engine with per-tenant namespaces.
3. **A mature keyword search stack already exists** (Elasticsearch /
   OpenSearch) and hybrid ranking is the main need. First move: add vector
   fields there rather than introducing a third system.

In all cases, object storage (S3) is the natural staging layer for bulk
embedding jobs, so re-embedding after a model change is a batch job that does
not touch the serving database until the swap.

## Sources

- Instacart Engineering, "How Instacart Built a Modern Search Infrastructure on Postgres": https://tech.instacart.com/how-instacart-built-a-modern-search-infrastructure-on-postgres-c528fa601d54
- InfoQ news coverage of the Instacart migration (Aug 2025): https://www.infoq.com/news/2025/08/instacart-elasticsearch-postgres
- Notion, "Two years of vector search at Notion" (Feb 2026): https://www.notion.com/blog/two-years-of-vector-search-at-notion
