# Keyword → Category Mapping Pipeline

Map a client's search keywords to their product-category catalog using the Gemini Batch
API, then transform the result into a final output file. Built for broad
general-merchandise / retail catalogs (Takealot, Tata CLiQ, Mr D, Tata 1mg, …).

```
search_query.tsv ─┐
                  ├─►  gemini_map_category.py  ─►  mapping_results.csv
category.tsv ─────┘            │                  mapping_results_job_costs.csv
                               │ (auto transform)
                               ▼
                       final_output.csv  +  final_output.tsv
```

Search_query data can be fetched from BQ with query:
SELECT 
  LOWER(REGEXP_REPLACE(TRIM(REPLACE(replace(REPLACE(replace( search_query,
                "'",
                ""), '[', ''),
            ']',
            ''), '"', ''), ' ' ), r'\s+', '')) AS trimmed_keyword,
  LOWER(TRIM(search_query, '[],",')) AS keywords,
  (IFNULL(LENGTH(search_query), 0) - IFNULL(LENGTH(REPLACE(search_query, ' ', '')), 0) + 1) AS word_cnt,
  SUM(request) AS request,
  SUM(response) AS response,
  CASE
    WHEN SUM(request) > 0 THEN SUM(response)* 100 / SUM(request)
    ELSE 0
END
  AS RR
FROM
  prj-onlinesales-prod-01.reporting.os_product_ads_search_query_request_report
WHERE
  marketplace_client_id = ""

  AND date >= CURRENT_DATE - 7
     AND date <= CURRENT_DATE - 1
      GROUP BY
        1,
        2,
        3
      Having request>0
      ORDER BY
        request DESC;

Category.csv data can be fetched from BQ with query :
"""SELECT category_l1, category_l2, category_l3, category_l4,
    category_l5, category_l6, category_l7, category_l8
from  reporting.oltp_merchandise_product_dimensions_100002
WHERE e_product_type IS NOT NULL and is_deleted = FALSE
group by 1,2,3,4,5,6,7,8"""


- **`gemini_map_category.py`** — *selects* the 0–3 best categories for each keyword from the catalog.
- A transform step then converts the mapper's output into the final 14-column output files.

## Requirements

```bash
pip install google-genai json_repair pandas pydantic
export GEMINI_API_KEY="your-key"        # or set it inline in constants.py (env wins)
```

## Quick start

```bash
# Uses the paths/settings in constants.py:
python gemini_map_category.py

# Or pass files explicitly (keywords, categories, output):
python gemini_map_category.py 1-mg/search_query.tsv 1-mg/category.tsv 1-mg/mapping_results.csv

# Sample run on the first 1000 keywords:
python gemini_map_category.py 1-mg/search_query.tsv 1-mg/category.tsv 1-mg/mapping_results.csv --rows_to_process 1000
```

Each run writes `mapping_results.csv`, `mapping_results_job_costs.csv`, and (automatically)
`final_output.csv` + `final_output.tsv` next to the output path.

---

## 1. Input files — format & required columns

> **Both input files are TSV (tab-separated) only.** The loaders read them with a tab
> delimiter regardless of file extension; comma-separated inputs will not parse correctly.

### `search_query.tsv` — the keywords to map
- TSV (tab-separated).
- **Required column: `keyword`.** The loader also accepts **`keywords`** (plural) as an alias if `keyword` is absent.
- Any other columns (`trimmed_keyword`, `word_cnt`, `request`, `response`, `RR`, …) are ignored.
- On load, keywords are whitespace-stripped, blanks dropped, and **de-duplicated**.

| keyword | (other columns ignored) |
|---|---|
| chicken | … |
| vitamin d | … |

### `category.tsv` — the client's category catalog
- TSV (tab-separated).
- Hierarchical columns **`category_l1 … category_l8`** 


| category_l1 | category_l2 | category_l3 | … category_l8 |
|---|---|---|---|
| vitamin & supplements | other vitamins | vitamin d3 | |
| ayurveda | stomach & liver care | liver care | |


---

## 2. Configuration — `constants.py`

All per-client / per-run settings live here. CLI args override the path settings.

### API
| Constant | Meaning |
|---|---|
| `GEMINI_API_KEY` | Gemini key. `GEMINI_API_KEY` env var wins over the inline value. |

### Input / output paths (defaults when no CLI args are given)
| Constant | Meaning |
|---|---|
| `KEYWORDS_PATH` | Default `search_query.tsv` (TSV input). |
| `CATEGORIES_PATH` | Default `category.tsv` (TSV input). |
| `OUTPUT_PATH` | Default mapping output CSV (long format). |
| `CACHE_PATH` | Default `cache/keyword_category_cache.tsv` — persistent cross-run keyword cache (TSV), separate from the output. Override with `--cache_file`; `--no_cache` disables it. |

### Client (substituted into the system prompt)
| Constant | Meaning |
|---|---|
| `CLIENT_NAME` | Client name shown to the model. **Set per client.** |
| `CLIENT_DESCRIPTION` | One-paragraph catalog/domain description. **Set per client** — it strongly shapes match quality. |

### Run / batch
| Constant | Default | Meaning |
|---|---|---|
| `MODEL` | `gemini-3.1-flash-lite` | Gemini model id. |
| `ROWS_PER_BATCH` | 100 | **Keywords packed into ONE model request.** |
| `MAX_REQUESTS_PER_JOB` | 100 | **Requests bundled into ONE batch job.** (So one job ≈ `ROWS_PER_BATCH × MAX_REQUESTS_PER_JOB` keywords.) |
| `RETRY_FAILED` | 2 | In-run retry passes over **failed** (rank = -1) keywords. |
| `RETRY_NO_MATCH` | 1 | In-run retry passes over **no-match** (rank = 0) keywords. |
| `MAX_MATCHES` | 3 | Max categories assigned per keyword (the "0–3"). |
| `TEMPERATURE` | 0.2 | Low for stable, repeatable mapping. |
| `THINKING_BUDGET` | 0 | Gemini thinking tokens; 0 = disabled (faster, cheaper). |

### Small-catalog amortization
| Constant | Default | Meaning |
|---|---|---|
| `SMALL_CATALOG_TOKEN_THRESHOLD` | 4096 | If the estimated system-prompt size is **below** this, raise the batch size (set to 0 to disable). |
| `SMALL_CATALOG_ROWS_PER_BATCH` | 300 | Batch size used for small catalogs, so the small repeated prefix is sent fewer times. |

### No-match retry nudge
| Constant | Meaning |
|---|---|
| `NO_MATCH_RETRY_NUDGE` | Extra leniency instruction appended **only** on no-match retry passes, so the re-ask differs from the first attempt. `""` disables it (plain re-run). |

### Cost (Gemini pricing per 1M tokens, batch rates)
| Constant | Meaning |
|---|---|
| `PRICING` | Per-model `{input, output}` $/1M tokens. |
| `BATCH_DISCOUNT` | 0.50 — Batch API is 50% off standard. |
| `CACHE_DISCOUNT` | 0.10 — cached input tokens are 90% off (applies to implicit-cache hits). |

### Columns & prompt
| Constant | Meaning |
|---|---|
| `CATEGORY_LEVEL_COLUMNS` | `category_l1 … l8` — the hierarchy columns read from `category.tsv`. |
| `OUTPUT_COLUMNS` | Columns of `mapping_results.csv` (long format). |
| `SYSTEM_PROMPT_INSTRUCTIONS` | The full mapping rubric (how to choose categories, scoring, audience/accessory rules). Edit with care — it's the heart of match quality. |

---

## 3. Outputs — files & structure

### `mapping_results.csv` (long format — one row per assigned category)
`keyword, rank, category_id, category, relevancy_score, reason`

| `rank` | Meaning |
|---|---|
| `1 … MAX_MATCHES` | Ranked category matches, best first. A keyword with 3 matches → 3 rows. |
| `0` | Explicit **no-match** — model ran fine but found no suitable category (one sentinel row). |
| `-1` | **Failed** — error / parse failure / missing answer. |

### `final_output.csv` + `final_output.tsv` (auto-generated by `write_final_output`)
The final 14-column transformed schema — **both files include the header**;
the `.tsv` is tab-separated.

`trimmed_keyword, keyword, sku_id, category_l1 … category_l8, score, count, source`

| Column | Derivation |
|---|---|
| (row filter) | **Only rank ≥ 1 rows are kept** (no-match/failed dropped). |
| `keyword` | mapping `keyword`, verbatim. |
| `trimmed_keyword` | `keyword` with **all whitespace removed** (`vitamin d` → `vitamind`). |
| `sku_id` | run date as `ddmmyyyy` (e.g. 2026-06-10 → `10062026`); same for all rows. |
| `category_l1 … l8` | the `category` path split on `" > "`, left-to-right, blank-padded. |
| `score` | `100` / `70` / `50` for rank `1` / `2` / `3`. |
| `count` | same as `score`. |
| `source` | `auto` if rank = 1, else `manual`. |

### `mapping_results_job_costs.csv` (per-job cost/token log)
Key columns: `run_id, job_number, model, duration_sec, rows, batches,
input_tokens, output_tokens, cached_tokens, thinking_tokens,
non_cached_input_cost, cached_input_cost, output_cost, thinking_cost,
total_cost, cumulative_cost`.

### CLI flags (`gemini_map_category.py`)
```
positional: keywords  categories  output     (default to the *_PATH constants)
--model               override MODEL
--rows_per_batch      override ROWS_PER_BATCH
--max_requests_per_job override MAX_REQUESTS_PER_JOB
--rows_to_process N   only the first N (deduped, not-yet-done) keywords  [great for samples]
--retry_failed N      override RETRY_FAILED
--retry_no_match N    override RETRY_NO_MATCH
--shard i/n           process only shard i of n (parallel/distributed runs)
--cache_file PATH     persistent keyword->category cache, separate from output (default: CACHE_PATH)
--no_cache            disable the persistent cache (no reuse, no writing)
```

---

## 4. The LLM flow & optimizations

Everything below is in `gemini_map_category.py`.

### Batch API
All model calls go through the **Gemini Batch API (50% cheaper** than standard). Requests are
written to a JSONL file, uploaded, submitted as a batch job, then polled to a terminal state.
Two knobs control packing: `ROWS_PER_BATCH` (keywords per request) × `MAX_REQUESTS_PER_JOB`
(requests per job).

### Structured output
Each request forces a JSON `response_schema`: per keyword the model returns `row_index`, the
echoed `kw`, a `matches[]` array (each `category_id` + `relevancy_score`), and a short `reason`.
`temperature=0.2` and `thinking_budget=0` keep it stable, fast, and cheap. Responses are parsed
with `json_repair` to tolerate minor JSON glitches.

### Answer alignment (reliability)
The model is told to **echo each keyword verbatim**. Answers are mapped back to keywords
**primarily by the echoed keyword**, with `row_index` as a fallback — a two-pass match with a
"used" guard. This prevents a dropped/merged/renumbered item from silently shifting every later
answer onto the wrong keyword.

### Hallucination guard
Any `category_id` the model returns that is **not in the catalog** is dropped (counted as
`bad_id_dropped`), so output never references invented categories.

### Token limits & output truncation
`gemini-3.1-flash-lite` allows **~1M input tokens** and **~64K output tokens** per request.
- **Input:** at ~10 tokens/category the catalog would need ~100k categories to approach the input cap, so it's rarely the binding limit. If a request *is* oversized, Gemini returns an error (no `response`) and `parse_results` marks that batch's keywords `rank=-1` (`ERROR`) — the run continues.
- **Output (the more likely limit):** if the model's answer for a request exceeds ~64K tokens it is **truncated** (`finish_reason = MAX_TOKENS`), not errored. `parse_results` handles this explicitly:
  - It inspects `finish_reason` and logs a clear **`OUTPUT TRUNCATED (MAX_TOKENS) — reduce ROWS_PER_BATCH (or MAX_MATCHES)`** warning so the cause is obvious in the logs.
  - Truncated-but-parseable responses are salvaged with `json_repair`; keywords that fell off the end become `rank=-1` (`MISSING`).
  - A truncated response with no usable content degrades to a per-**batch** `parse_err` (≤`ROWS_PER_BATCH` keywords, rank=-1, retryable) — **not** a whole-job `JOB_ERROR`.
- **The fix when you see truncation:** lower `ROWS_PER_BATCH` (fewer answers per response) or `MAX_MATCHES`. Watch for `got X/Y results` (X < Y) and nonzero `missing`/`parse_err` in the `[parse]` log lines as the signal.
- For very large catalogs that hit the *input* limit, the real solution is retrieval pre-filtering (send only the top-K candidate categories per keyword) — a larger, separate change.

### Caching strategy (and why)
We deliberately **do not use explicit `CachedContent` caching.** It was evaluated and removed:
output tokens dominate cost on flash-lite, and a cached prefix is already ~95% off, so the
savings were marginal versus the added cache lifecycle (create/TTL/delete) and storage cost.
Instead we rely on **free, automatic implicit caching** of the inline prompt, plus the
amortization lever below.

### Small-catalog amortization (fallback)
The catalog (system prompt) is re-sent **once per request**. For a small catalog that prefix is
cheap, but we still cut cost by sending it **fewer times**: when the estimated system-prompt size
is below `SMALL_CATALOG_TOKEN_THRESHOLD`, the effective batch size is raised to
`SMALL_CATALOG_ROWS_PER_BATCH` (e.g. 1000 keywords → 4 requests instead of 10).

> Why not always use bigger batches (even with caching)? When caching is effective the prefix
> is already near-free, so larger batches buy almost nothing on cost while **trading answer
> quality** (more keywords per request = more drops/misalignment). So big batches are reserved
> for the small-catalog / no-effective-cache case.

### Retry / fallback logic
- **`RETRY_FAILED`** passes re-run keywords that came back `rank = -1` (stale failure rows are dropped first).
- **`RETRY_NO_MATCH`** passes re-ask keywords that came back `rank = 0`, this time with the leniency `NO_MATCH_RETRY_NUDGE` appended so the re-ask actually differs.
- A job that **throws** (upload/parse/job failure) marks its keywords `JOB_ERROR` (retryable) instead of crashing the whole run.

### Smart resume & crash recovery
Output is **flushed to disk after every job**, so results persist at job granularity. If a run
crashes partway, all completed-and-flushed jobs are safe in `mapping_results.csv`; only the
in-flight job's results are lost. Re-running with the same output path **skips keywords already
done** (any row with rank ≥ 0) and **re-tries only previous failures** (rank < 0), dropping their
stale rows — so no completed work is redone or duplicated.

> Caveats: (1) a Gemini batch job already running server-side at the moment of a crash is **not**
> re-attached — resume submits a fresh job for those keywords (you may pay twice for the in-flight
> job). (2) `final_output.csv`/`.tsv` is written only at the end; a crashed run leaves the partial
> `mapping_results.csv` — finish the resume (or run `write_final_output` on it) to regenerate them.

### Persistent keyword cache (cross-run reuse)
Smart resume only reuses results within the **same** output file. The persistent cache
(`--cache_file`, default `CACHE_PATH` in `constants.py`) is a **separate TSV file** that carries
mapped keywords across runs **regardless of the output path**:
- **On load** — any input keyword already in the cache (with rank ≥ 0: a match or an explicit
  no-match) is reused from the cache and **not re-sent to the LLM**; its rows are written into
  this run's output. Only the remaining keywords go to Gemini.
- **On finish** — every keyword mapped this run is folded back into the cache
  (`cache = old ∪ this run's rank ≥ 0 rows`, current run wins on conflicts). The cache only
  grows; failures (rank < 0) are never cached, so they retry next time.
- `--no_cache` disables both reuse and writing.

> Caveats: (1) The cache is keyed by **keyword text only** and is intended for **one
> client/catalog** — keep a separate cache file per client. The cached `category` *path text* is
> reused as-is (and `final_output` is built from that path, so it stays correct), but the
> integer `category_id` is assigned per-catalog by file order and can be stale if reused against
> a different catalog. (2) The cache never expires/evicts in this version.

### Sharding
`--shard i/n` splits the deduped keyword set into `n` contiguous shards and processes only shard
`i` — for running pieces in parallel or across machines, all appending into separate outputs.

### Cost accounting
`compute_costs` applies the batch discount and the cache discount to reported cached tokens, logs
**per-job** cost to `*_job_costs.csv` with a running cumulative, and prints an end-of-run summary
plus a `relevancy_score` distribution.
