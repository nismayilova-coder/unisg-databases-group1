# Demo guide: Storage & Indexing (about 5 minutes)

> **Easiest way to show it: open `demo.ipynb` in VS Code.** It has the same 5 steps, each with a short explanation, the code, and the result under the code (including the people the search found). To run it again: click **Run All** at the top. The kernel must be the Anaconda Python ("Python 3"). The `demo.py` steps below are the same demo as a terminal script.

The demo runs **`demo.py`** on the **1 million real-text profiles** in our PostgreSQL database. It has 5 steps. Each step answers one question from the presentation.

---

## Before the demo (on the morning of the presentation)

1. **Start Docker Desktop** (the whale icon in the menu bar must be steady, not moving).
2. Open **VS Code** with the folder `Databases project`.
3. Open the terminal in VS Code: menu **Terminal → New Terminal**.
4. Start the database (if it is not already running):

```bash
docker compose up -d
```

5. Do one full test run. It takes about 30 seconds and saves the output with today's date:

```bash
python3 demo.py --no-pause > demo_runs/demo_output_$(date +%Y-%m-%d).txt 2>&1
```

6. Open the new file in `demo_runs/` in VS Code. This is the run you can show if something goes wrong live ("I ran it this morning, here is the output").

> **Important:** do **not** run `06_benchmark.py`, `14_filtered_search.py` or other benchmark scripts before the demo. They drop the HNSW index on the 1M table. If that happens, rebuild it (about 4 minutes):
>
> ```bash
> docker exec search_retrieval_db psql -U postgres -d search_retrieval -c "SET maintenance_work_mem='4GB'; CREATE INDEX IF NOT EXISTS user_embeddings_hnsw ON bench_1m.user_embeddings USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64);"
> ```

---

## During the demo

Run it live, with pauses. Press **Enter** to go to the next step while you explain:

```bash
python3 demo.py
```

The whole demo uses one query: **"PhD student in biology"**.

### Step 1: Two storage designs (what to say)

*"Here are our two designs with one million profiles. `users_inline` has the vector inside the profile row. Because the rows are about 5 KB, Postgres moves big values to TOAST: look, 3.9 GB of TOAST. `user_embeddings` is our separate table: only the user id and the vector, no TOAST at all."*

What it shows: table sizes from Postgres itself (main table, TOAST, total).

### Step 2: Exact search without an index

*"Now we search without any index. Postgres compares the query with every one of the one million rows. The inline table takes about 3.6 seconds. The separate table takes about 0.2 seconds. That is the 12 times difference from our slides, and the reason is TOAST. The plan shows a full scan with a sort. These 10 results are the true answer; we use them to check the index."*

What it shows: the same search on both tables, timed; the query plan (`Sort`, `Gather Merge` = full scan).

### Step 3: The same search with HNSW

*"Now the same search uses the HNSW index. It takes about 3 milliseconds instead of 200. In the plan you see 'Index Scan using user_embeddings_hnsw'. Recall is 0.9: it found 9 of the 10 true best profiles. Now look at the people: the first one is a 93-year-old biologist with a high-school degree. The topic is right, but the level is wrong. Vector search only understands meaning, not rules like 'PhD student'."*

What it shows: time with ef_search 40 (default) and 100, recall against step 2, the plan, the top 5 people.

### Step 4: Add a filter

*"So we add a normal SQL filter: graduates under 30, which is about 1% of the profiles. With pgvector's default settings, we get only 6 of the 10 results we asked for, and no error. HNSW gives its nearest candidates first, and the filter throws most of them away. With iterative scan turned on, the index keeps searching, and we get all 10. Now everyone is a young graduate in biology."*

What it shows: number of results with iterative scan off vs on; top 5 people with the filter.

### Step 5: A new student signs up

*"Last question: maintenance. A new student signs up. We insert the profile and its vector; Postgres updates the HNSW index during the insert. It takes a few milliseconds. And when we search for 'coral reef microbiology', the new student is number one immediately. No rebuild needed. At the end we roll back, so the database stays clean."*

What it shows: insert time, search time, rank of the new student. The insert is inside a transaction and is undone at the end.

---

## Numbers from the last run (16 Dec 2026)

| Step | Result |
|---|---|
| Exact search, inline | ~3,650 ms |
| Exact search, separate | ~220 ms |
| HNSW, ef_search 40 / 100 | 2.7 / 3.1 ms, recall 0.9 |
| Filter, iterative scan off / on | 6 / 10 results |
| New student: insert / search | 18 ms / 7 ms, rank 1 |

Times change a little on every run. The first run after starting Docker is slower, because the data is not in memory yet. That is why you do a test run in the morning.

## If something goes wrong

| Problem | Fix |
|---|---|
| `connection refused` | Docker is not running: start Docker Desktop, then `docker compose up -d` |
| Step 3 is slow (hundreds of ms) and the plan shows no `Index Scan` | The HNSW index is missing: rebuild it with the command above |
| The live run hangs or fails | Open the saved file in `demo_runs/` and walk through it instead |
