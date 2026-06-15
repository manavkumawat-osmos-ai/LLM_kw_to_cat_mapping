"""
Map each search keyword to its best-fitting marketplace categories (0-3, ranked)
with the Gemini Batch API, for a broad general-merchandise catalog.

Unlike gemini_classify.py (which VALIDATES a pre-existing (keyword, category) pair),
this script SELECTS categories: the full category catalog for a client is embedded
in the system prompt and the model picks the 0-3 best categories for each keyword.

Inputs (two TSVs, tab-separated):
    search_query.tsv : a `keyword` column (the keywords to map).
    categories.tsv   : the category catalog, hierarchical columns
                       category_l1, category_l2, category_l3 ... (deeper levels may be empty).

The model sees the keyword and the enumerated catalog (each category prefixed with a
stable integer category_id) and returns, per keyword, 0-3 category_ids ranked best
first, each with a relevancy_score, plus a short reason. 0 matches = no good fit.

Output (long format, the parent folder is auto-created):
    OUT.csv : one row PER ASSIGNED CATEGORY ->
        keyword, rank, category_id, category, relevancy_score, reason
    - keyword with 3 matches -> 3 rows (rank 1/2/3); 1 match -> 1 row.
    - no-match keyword (0 matches) -> single sentinel row: rank=0, blank category,
      relevancy_score=-1 (so resume still sees it).
    - errored/parse-failed/missing rows -> rank=-1, relevancy_score=-1.

Resume support: if OUT.csv already exists, keywords already present are skipped from
the input and new results are appended.

Usage:
    python gemini_map_category.py search_query.tsv categories.tsv out/mapping_results.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import os
import time

import json_repair
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


from constants import (
    GEMINI_API_KEY, KEYWORDS_PATH, CATEGORIES_PATH, OUTPUT_PATH, CACHE_PATH,
    CLIENT_NAME, CLIENT_DESCRIPTION, SYSTEM_PROMPT_INSTRUCTIONS, NO_MATCH_RETRY_NUDGE,
    MODEL, ROWS_PER_BATCH, MAX_REQUESTS_PER_JOB, RETRY_FAILED, RETRY_NO_MATCH, MAX_MATCHES,
    TEMPERATURE, THINKING_BUDGET, PRICING, BATCH_DISCOUNT, CACHE_DISCOUNT,
    CATEGORY_LEVEL_COLUMNS, OUTPUT_COLUMNS,
    SMALL_CATALOG_TOKEN_THRESHOLD, SMALL_CATALOG_ROWS_PER_BATCH,
)


def build_category_path(row, level_cols) -> str:
    """Join the present hierarchical levels into 'L1 > L2 > L3 > ...'."""
    parts = []
    for c in level_cols:
        v = str(row.get(c, "") or "").strip()
        if v and v.lower() != "nan":
            parts.append(v)
    return " > ".join(parts)


def build_system_prompt(catalog: pd.DataFrame, extra: str = "") -> str:
    """System instruction = task text (client placeholders filled) + the enumerated
    catalog, optionally followed by `extra` (e.g. the no-match retry nudge).

    The catalog listing is identical across every batch of a run, so it is a good
    candidate for Gemini implicit caching.
    """
    instructions = (SYSTEM_PROMPT_INSTRUCTIONS
                    .replace("{CLIENT_NAME}", CLIENT_NAME)
                    .replace("{CLIENT_DESCRIPTION}", CLIENT_DESCRIPTION)
                    .replace("{MAX_MATCHES}", str(MAX_MATCHES)))
    lines = [f"{int(r.category_id)}: {r.category}" for r in catalog.itertuples(index=False)]
    catalog_listing = "AVAILABLE CATEGORIES (id: path):\n" + "\n".join(lines)
    prompt = f"{instructions}\n\n{catalog_listing}"
    if extra:
        prompt = f"{prompt}\n\n{extra}"
    return prompt.strip()


class Match(BaseModel):
    category_id: int
    relevancy_score: int


class MapResult(BaseModel):
    row_index: int
    kw: str = ""          # echoed verbatim by the model; primary alignment key
    matches: list[Match]
    reason: str


class BatchOut(BaseModel):
    results: list[MapResult]


RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "results": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "row_index": {"type": "INTEGER"},
                    "kw": {"type": "STRING"},
                    "matches": {
                        "type": "ARRAY",
                        "maxItems": MAX_MATCHES,
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "category_id":     {"type": "INTEGER"},
                                "relevancy_score": {"type": "INTEGER"},
                            },
                            "required": ["category_id", "relevancy_score"],
                            "propertyOrdering": ["category_id", "relevancy_score"],
                        },
                    },
                    "reason": {"type": "STRING"},
                },
                "required": ["row_index", "kw", "matches", "reason"],
                "propertyOrdering": ["row_index", "kw", "matches", "reason"],
            },
        }
    },
    "required": ["results"],
}


def extract_tokens(batch_result):
    try:
        usage = batch_result["response"].get("usageMetadata") \
             or batch_result["response"].get("usage_metadata", {})
        return (
            usage.get("promptTokenCount")        or usage.get("prompt_token_count", 0),
            usage.get("candidatesTokenCount")    or usage.get("candidates_token_count", 0),
            usage.get("cachedContentTokenCount") or usage.get("cached_content_token_count", 0),
            usage.get("thoughtsTokenCount")      or usage.get("thoughts_token_count", 0),
        )
    except (KeyError, AttributeError):
        return 0, 0, 0, 0


def compute_costs(in_tok, out_tok, cached_tok, thoughts_tok, model):
    """Return a dict with the cost breakdown for these token counts."""
    price = PRICING.get(model, PRICING["gemini-flash-latest"])
    non_cached_in = max(0, in_tok - cached_tok)
    non_cached_cost = (non_cached_in / 1_000_000) * price["input"]  * BATCH_DISCOUNT
    cached_cost     = (cached_tok    / 1_000_000) * price["input"]  * CACHE_DISCOUNT
    output_cost     = (out_tok       / 1_000_000) * price["output"] * BATCH_DISCOUNT
    thoughts_cost   = (thoughts_tok  / 1_000_000) * price["output"] * BATCH_DISCOUNT
    total           = non_cached_cost + cached_cost + output_cost + thoughts_cost
    return {
        "non_cached_input_cost": non_cached_cost,
        "cached_input_cost":     cached_cost,
        "output_cost":           output_cost,
        "thinking_cost":         thoughts_cost,
        "total_cost":            total,
    }


def print_cost_summary(in_tok, out_tok, cached_tok, thoughts_tok, model, label="COST SUMMARY"):
    c = compute_costs(in_tok, out_tok, cached_tok, thoughts_tok, model)
    print(f"\n=== {label} ===")
    print(f"model              : {model}")
    print(f"input tokens       : {in_tok:>12,}   (cached: {cached_tok:,})")
    print(f"output tokens      : {out_tok:>12,}")
    print(f"thinking tokens    : {thoughts_tok:>12,}")
    print(f"non-cached input   : ${c['non_cached_input_cost']:>9.4f}")
    print(f"cached input       : ${c['cached_input_cost']:>9.4f}")
    print(f"output             : ${c['output_cost']:>9.4f}")
    print(f"thinking           : ${c['thinking_cost']:>9.4f}")
    print(f"TOTAL              : ${c['total_cost']:>9.4f}")
    return c["total_cost"]


JOB_COST_COLS = [
    "run_id", "job_number", "jobs_in_run", "model",
    "started_at", "finished_at", "duration_sec",
    "rows", "batches", "rows_per_batch",
    "input_tokens", "output_tokens", "cached_tokens", "thinking_tokens",
    "non_cached_input_cost", "cached_input_cost", "output_cost", "thinking_cost",
    "total_cost", "cumulative_cost",
]


def append_job_cost(path, row):
    """Append one job's cost row to the CSV (writing header if file is new)."""
    is_new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=JOB_COST_COLS)
        if is_new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in JOB_COST_COLS})


def sanitize(text: str) -> str:
    if not text:
        return ""
    return " ".join(text.replace("\t", " ").replace("\n", " ").split()).strip()


# Final transformed output: bridges the mapper's long-format result into the column schema
# that gemini_classify.py consumes (its INPUT_COLUMNS), 14 columns in this exact order.
FINAL_OUTPUT_COLUMNS = [
    "trimmed_keyword", "keyword", "sku_id",
    "category_l1", "category_l2", "category_l3", "category_l4",
    "category_l5", "category_l6", "category_l7", "category_l8",
    "score", "count", "source",
]
_RANK_SCORE = {1: 100, 2: 70, 3: 50}   # relevancy score assigned by match rank


def write_final_output(mapping_df: pd.DataFrame, output_path: str, sku_date=None) -> pd.DataFrame:
    """Transform mapping_results (keyword, rank, category_id, category, ...) into the
    classify-input schema and write final_output.csv + final_output.tsv (both with header)
    next to output_path. Keeps only real matches (rank 1/2/3); drops no-match/failed rows."""
    df = mapping_df.copy()
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    n_in = len(df)
    df = df[df["rank"].isin([1, 2, 3])].reset_index(drop=True)
    logger.info(f"[final] kept {len(df):,} matched rows (rank 1/2/3); dropped {n_in - len(df):,} no-match/failed")

    sku_id = (sku_date or dt.datetime.now()).strftime("%d%m%Y")

    out = pd.DataFrame(index=df.index)
    out["trimmed_keyword"] = df["keyword"].astype(str).map(lambda k: "".join(k.split()))
    out["keyword"]         = df["keyword"].astype(str)
    out["sku_id"]          = sku_id

    # category "L1 > L2 > ..." -> category_l1..l8 (left-to-right, blank-padded)
    level_cols = CATEGORY_LEVEL_COLUMNS  # category_l1..l8
    levels = df["category"].astype(str).str.split(" > ", expand=True)
    levels = levels.reindex(columns=range(len(level_cols)))
    levels.columns = level_cols
    for c in level_cols:
        out[c] = levels[c].fillna("").astype(str)

    rank = df["rank"].astype(int)
    out["score"]  = rank.map(_RANK_SCORE)
    out["count"]  = out["score"]
    out["source"] = rank.map(lambda r: "auto" if r == 1 else "manual")

    out = out[FINAL_OUTPUT_COLUMNS]

    out_dir = os.path.dirname(output_path) or "."
    csv_path = os.path.join(out_dir, "final_output.csv")
    tsv_path = os.path.join(out_dir, "final_output.tsv")
    out.to_csv(csv_path, index=False)
    out.to_csv(tsv_path, index=False, sep="\t")
    logger.info(f"[final] wrote {len(out):,} rows -> {csv_path} and {tsv_path} (sku_id={sku_id})")
    return out


def make_jsonl(df: pd.DataFrame, jsonl_path: str, batch_size: int, system_prompt: str):
    batches_info = []
    n_batches = (len(df) + batch_size - 1) // batch_size
    logger.info(f"[jsonl] writing {n_batches} batch request(s) -> {jsonl_path}")

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for batch_idx in range(n_batches):
            s, e = batch_idx * batch_size, min((batch_idx + 1) * batch_size, len(df))
            chunk = df.iloc[s:e]

            items = [{
                "row_index": i,
                "kw":        str(chunk.iloc[i]["keyword"]).strip(),
            } for i in range(len(chunk))]

            req = {
                "key": f"batch-{batch_idx}",
                "request": {
                    "contents": [{"parts": [{"text": json.dumps(items, ensure_ascii=False)}], "role": "user"}],
                    "generation_config": {
                        "temperature": TEMPERATURE,
                        "response_mime_type": "application/json",
                        "response_schema": RESPONSE_SCHEMA,
                        "thinking_config": {"thinking_budget": THINKING_BUDGET},
                    },
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                },
            }
            f.write(json.dumps(req) + "\n")
            batches_info.append((batch_idx, s, e))

    size_kb = os.path.getsize(jsonl_path) / 1024
    logger.info(f"[jsonl] created {jsonl_path} ({size_kb:,.1f} KB, {n_batches} request(s))")
    return batches_info


def run_job(client, jsonl_path: str, model: str):
    logger.info(f"[upload] sending {jsonl_path} to Gemini Files API ...")
    uploaded = client.files.upload(
        file=jsonl_path,
        config=types.UploadFileConfig(mime_type="application/json"),
    )
    logger.info(f"[upload] done. file name: {uploaded.name}")

    logger.info(f"[job] creating batch job with model={model}")
    job = client.batches.create(
        model=f"models/{model}",
        src=uploaded.name,
        config={"display_name": f"kw-cat-mapping-{int(time.time())}"},
    )
    logger.info(f"[job] created: {job.name}")

    terminal = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED",
                "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
    job = client.batches.get(name=job.name)
    t0 = time.time()
    last_state = None
    while job.state.name not in terminal:
        if job.state.name != last_state:
            logger.info(f"[job] state -> {job.state.name}")
            last_state = job.state.name
        else:
            logger.info(f"[job] [{int(time.time()-t0)}s] still {job.state.name}")
        time.sleep(30)
        job = client.batches.get(name=job.name)
    logger.info(f"[job] terminal state: {job.state.name} after {int(time.time()-t0)}s")

    return job, uploaded


def parse_results(client, job, df: pd.DataFrame, batches_info, id_to_path: dict):
    if job.state.name != "JOB_STATE_SUCCEEDED":
        err = getattr(job, "error", None)
        logger.error(f"[parse] job did not succeed: {job.state.name}  error={err}")
        raise RuntimeError(f"Batch job failed: {job.state.name}")

    logger.info(f"[download] fetching {job.dest.file_name}")
    raw = client.files.download(file=job.dest.file_name).decode("utf-8")
    lines = raw.strip().split("\n")
    logger.info(f"[download] got {len(lines)} batch result line(s)")

    rows = []
    tok_in = tok_out = tok_cached = tok_thoughts = 0
    n_success = n_error = n_parse_err = n_missing = 0
    n_nomatch = n_bad_id = 0

    def err_row(keyword, rank, score, reason):
        return {"keyword": keyword, "rank": rank, "category_id": "",
                "category": "", "relevancy_score": score, "reason": reason}

    for line in lines:
        batch_result = json.loads(line)
        ti, to, tc, tth = extract_tokens(batch_result)
        tok_in       += ti
        tok_out      += to
        tok_cached   += tc
        tok_thoughts += tth
        batch_idx = int(batch_result["key"].split("-")[1])
        s, e = next((s, e) for b, s, e in batches_info if b == batch_idx)
        chunk = df.iloc[s:e]

        if "response" not in batch_result:
            err = batch_result.get("error", {}).get("message", "unknown")
            logger.warning(f"[parse] batch {batch_idx}: no response. error={err}")
            for _, r in chunk.iterrows():
                rows.append(err_row(r["keyword"], -1, -1, f"ERROR: {err}"[:80]))
                n_error += 1
            continue

        try:
            cand = batch_result["response"]["candidates"][0]
            finish = cand.get("finishReason") or cand.get("finish_reason")
            if finish == "MAX_TOKENS":
                logger.warning(f"[parse] batch {batch_idx}: OUTPUT TRUNCATED (MAX_TOKENS) on "
                               f"{len(chunk)} keywords — reduce ROWS_PER_BATCH (or MAX_MATCHES).")
            elif finish and finish not in ("STOP", None):
                logger.warning(f"[parse] batch {batch_idx}: finish_reason={finish}")
            # Extraction is inside the try so a truncated/blocked response with no
            # content.parts degrades to this batch's parse_err (rank=-1, retryable) instead
            # of raising out of parse_results and failing the WHOLE job as JOB_ERROR.
            text = cand["content"]["parts"][0]["text"]
            data = json_repair.loads(text)
            parsed = BatchOut(**data)
        except (ValidationError, Exception) as ex:
            logger.error(f"[parse] batch {batch_idx}: JSON parse failed - {ex}")
            for _, r in chunk.iterrows():
                rows.append(err_row(r["keyword"], -1, -1, f"PARSE_ERROR: {str(ex)[:60]}"))
                n_parse_err += 1
            continue

        # Align answers to keywords by the model's ECHOED keyword (primary), falling back
        # to row_index for any keyword the model didn't echo verbatim. Matching on
        # row_index alone is unsafe: if the model drops/merges one item and renumbers,
        # every later answer maps to the wrong keyword. Keywords are unique within a batch
        # (global dedup), so verbatim-kw matching is reliable. Two passes with a "used"
        # guard so a single result is never assigned to two keywords.
        def _norm(s):
            return str(s).strip()

        by_kw = {}
        for res in parsed.results:
            k = _norm(res.kw)
            if k and k not in by_kw:
                by_kw[k] = res
        by_idx = {res.row_index: res for res in parsed.results}

        chunk_rows = list(chunk.iterrows())
        assigned = [None] * len(chunk_rows)
        used = set()
        n_kwmatch = n_idxfallback = n_realigned = 0

        # Pass 1: exact echoed-keyword match (authoritative).
        for i, (_, r) in enumerate(chunk_rows):
            cand = by_kw.get(_norm(r["keyword"]))
            if cand is not None and id(cand) not in used:
                assigned[i] = cand
                used.add(id(cand))
                n_kwmatch += 1
                if cand.row_index != i:
                    n_realigned += 1   # model's row_index was wrong; the echoed kw saved us
        # Pass 2: row_index fallback, only to results not already claimed by a kw match.
        for i, (_, r) in enumerate(chunk_rows):
            if assigned[i] is not None:
                continue
            cand = by_idx.get(i)
            if cand is not None and id(cand) not in used:
                assigned[i] = cand
                used.add(id(cand))
                n_idxfallback += 1

        logger.info(f"[parse] batch {batch_idx}: got {len(parsed.results)}/{len(chunk)} results")
        for i, (_, r) in enumerate(chunk_rows):
            keyword = r["keyword"]
            out = assigned[i]
            if out is None:
                rows.append(err_row(keyword, -1, -1, "MISSING"))
                n_missing += 1
                continue

            reason = sanitize(out.reason)
            # Keep only valid catalog ids (hallucination guard), cap to MAX_MATCHES.
            valid = []
            for m in out.matches:
                if m.category_id in id_to_path:
                    valid.append(m)
                else:
                    n_bad_id += 1
            valid = valid[:MAX_MATCHES]

            if not valid:
                # No good category -> single sentinel row so resume sees this keyword.
                rows.append(err_row(keyword, 0, -1, reason or "NO_MATCH"))
                n_nomatch += 1
                continue

            for rank, m in enumerate(valid, start=1):
                rows.append({
                    "keyword":         keyword,
                    "rank":            rank,
                    "category_id":     m.category_id,
                    "category":        id_to_path[m.category_id],
                    "relevancy_score": m.relevancy_score,
                    "reason":          reason,
                })
            n_success += 1

        if n_realigned or n_idxfallback:
            logger.info(f"[parse] batch {batch_idx}: alignment kw-matched={n_kwmatch} "
                        f"realigned={n_realigned} idx-fallback={n_idxfallback}")

    logger.info(f"[parse] success={n_success} no_match={n_nomatch} "
                f"error={n_error} parse_err={n_parse_err} missing={n_missing} bad_id_dropped={n_bad_id}")
    logger.info(f"[tokens] input={tok_in:,} output={tok_out:,} cached={tok_cached:,} thoughts={tok_thoughts:,}")
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS), (tok_in, tok_out, tok_cached, tok_thoughts)


def read_keywords(path: str) -> pd.DataFrame:
    """Read the search_query TSV; require a `keyword` column; dedup & drop blanks.
    Accepts `keywords` (plural) as an alias when `keyword` is absent (some exports use it).
    Input is tab-separated only."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "keyword" not in df.columns and "keywords" in df.columns:
        df = df.rename(columns={"keywords": "keyword"})
        logger.info("[load] using 'keywords' column as 'keyword'")
    if "keyword" not in df.columns:
        raise ValueError(f"{path}: missing required 'keyword' column (found {list(df.columns)})")
    df["keyword"] = df["keyword"].astype(str).str.strip()
    df = df[df["keyword"] != ""]
    before = len(df)
    df = df.drop_duplicates(subset=["keyword"]).reset_index(drop=True)
    if before != len(df):
        logger.info(f"[load] dropped {before - len(df)} duplicate keyword rows")
    return df[["keyword"]]


def read_categories(path: str):
    """Read the categories TSV; assign a stable category_id (file order) and build the
    'L1 > L2 > ...' path. Returns (catalog_df[category_id, category], id_to_path).
    Input is tab-separated only."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    level_cols = [c for c in CATEGORY_LEVEL_COLUMNS if c in df.columns]
    if not level_cols:
        raise ValueError(
            f"{path}: no hierarchical category columns found; expected at least "
            f"'category_l1' (looked for {CATEGORY_LEVEL_COLUMNS})")

    df["category"] = df.apply(lambda r: build_category_path(r, level_cols), axis=1)
    df = df[df["category"] != ""].reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=["category"]).reset_index(drop=True)
    if before != len(df):
        logger.info(f"[catalog] dropped {before - len(df)} duplicate category paths")
    df.insert(0, "category_id", range(len(df)))

    catalog = df[["category_id", "category"]].copy()
    id_to_path = dict(zip(catalog["category_id"].tolist(), catalog["category"].tolist()))
    logger.info(f"[catalog] {len(catalog):,} categories loaded (levels: {level_cols})")
    return catalog, id_to_path


def parse_shard(shard: str | None):
    if not shard:
        return None
    try:
        i_str, n_str = shard.split("/")
        i, n = int(i_str), int(n_str)
        if n < 1 or i < 1 or i > n:
            raise ValueError
        return i, n
    except Exception:
        raise SystemExit(f"--shard must be like '1/4'; got {shard!r}")


def failed_keys(out_df: pd.DataFrame) -> set:
    """Keywords whose best row is a failure sentinel (rank < 0, i.e. ERROR/PARSE_ERROR/
    MISSING/JOB_ERROR). A keyword with any rank >= 0 row (a match, rank>=1, or an explicit
    no-match, rank==0) is considered done. Used by smart-resume and in-run retry."""
    if out_df is None or len(out_df) == 0:
        return set()
    r = pd.to_numeric(out_df["rank"], errors="coerce")
    best = out_df.assign(_r=r).groupby("keyword")["_r"].max()
    return set(best[best.isna() | (best < 0)].index.astype(str))


def nomatch_keys(out_df: pd.DataFrame) -> set:
    """Keywords whose best row is an explicit no-match (rank == 0): the model ran fine
    but found no suitable category. Excludes matched (rank>=1) and failed (rank<0)."""
    if out_df is None or len(out_df) == 0:
        return set()
    r = pd.to_numeric(out_df["rank"], errors="coerce")
    best = out_df.assign(_r=r).groupby("keyword")["_r"].max()
    return set(best[best == 0].index.astype(str))


def mapped_keys(df: pd.DataFrame) -> set:
    """Keywords whose best row is a real result (rank >= 0): a match (rank>=1) or an explicit
    no-match (rank==0). Excludes failures (rank<0). These are the keywords worth caching /
    reusing across runs."""
    if df is None or len(df) == 0:
        return set()
    r = pd.to_numeric(df["rank"], errors="coerce")
    best = df.assign(_r=r).groupby("keyword")["_r"].max()
    return set(best[best >= 0].index.astype(str))


def read_cache(path: str) -> pd.DataFrame | None:
    """Read the persistent keyword->category cache (TSV; same long-format schema as the
    output). Returns None if the file is absent or empty."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "keyword" not in df.columns or "rank" not in df.columns:
        logger.warning(f"[cache] {path} missing 'keyword'/'rank' columns; ignoring cache")
        return None
    logger.info(f"[cache] loaded {len(df):,} cached row(s) from {path}")
    return df.reindex(columns=OUTPUT_COLUMNS)


def update_cache(cache_path: str, out_df: pd.DataFrame, prev_cache: pd.DataFrame | None):
    """Rebuild the cache as prev_cache UNION this run's mapped rows (rank>=0), deduped per
    keyword with the current run winning, and write it to cache_path (TSV)."""
    if not cache_path:
        return
    new_rows = out_df.reindex(columns=OUTPUT_COLUMNS).copy()
    new_rows = new_rows[new_rows["keyword"].astype(str).isin(mapped_keys(new_rows))]

    if prev_cache is not None and len(prev_cache):
        prev = prev_cache.reindex(columns=OUTPUT_COLUMNS)
        prev = prev[~prev["keyword"].astype(str).isin(set(new_rows["keyword"].astype(str)))]
        merged = pd.concat([prev, new_rows], ignore_index=True)
    else:
        merged = new_rows

    for col in ("rank", "category_id", "relevancy_score"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce").astype("Int64")

    cache_dir = os.path.dirname(cache_path)
    if cache_dir and not os.path.isdir(cache_dir):
        os.makedirs(cache_dir, exist_ok=True)
    merged.to_csv(cache_path, sep="\t", index=False)
    n_kw = merged["keyword"].astype(str).nunique()
    logger.info(f"[cache] wrote {len(merged):,} row(s) / {n_kw:,} keyword(s) -> {cache_path}")


def run_batches(client, work_df, model, rows_per_batch, max_requests_per_job,
                system_prompt, id_to_path, output_path, run_id, job_cost_path,
                cumulative_cost, phase, on_job_result):
    """Run work_df through the job/batch machinery. After each job, call
    on_job_result(result_df, label) so the caller can append + flush incrementally.
    A job that throws (upload/job/parse failure) is caught and its keywords are written
    as JOB_ERROR rows (rank=-1) so they remain retryable instead of crashing the run.
    Returns ((tot_in, tot_out, tot_cached, tot_thoughts), cumulative_cost)."""
    tot_in = tot_out = tot_cached = tot_thoughts = 0
    if len(work_df) == 0:
        return (0, 0, 0, 0), cumulative_cost

    n_batches = (len(work_df) + rows_per_batch - 1) // rows_per_batch
    n_jobs    = (n_batches + max_requests_per_job - 1) // max_requests_per_job
    logger.info(f"[plan:{phase}] rows={len(work_df):,}  batches={n_batches:,}  jobs={n_jobs}")

    for job_idx in range(n_jobs):
        batch_lo = job_idx * max_requests_per_job
        batch_hi = min((job_idx + 1) * max_requests_per_job, n_batches)
        row_lo   = batch_lo * rows_per_batch
        row_hi   = min(batch_hi * rows_per_batch, len(work_df))
        job_df   = work_df.iloc[row_lo:row_hi].reset_index(drop=True)
        label    = f"{phase}-job{job_idx + 1}/{n_jobs}"

        logger.info("=" * 60)
        logger.info(f"[{label}] rows {row_lo:,}-{row_hi:,} "
                    f"({len(job_df):,} rows, {batch_hi - batch_lo} batches)")
        logger.info("=" * 60)

        jsonl_path = output_path.replace(".csv", f"_{phase}_job{job_idx}_requests.jsonl")
        batches_info = make_jsonl(job_df, jsonl_path, rows_per_batch, system_prompt)
        job_started_at = dt.datetime.now()
        uploaded = None
        try:
            job, uploaded = run_job(client, jsonl_path, model)
            result_df, (ti, to_, tc, tth) = parse_results(client, job, job_df, batches_info, id_to_path)
        except Exception as ex:
            logger.error(f"[{label}] job failed: {ex} -> marking {len(job_df)} keyword(s) "
                         f"as JOB_ERROR (retryable)")
            result_df = pd.DataFrame(
                [{"keyword": k, "rank": -1, "category_id": "", "category": "",
                  "relevancy_score": -1, "reason": f"JOB_ERROR: {str(ex)[:60]}"}
                 for k in job_df["keyword"]],
                columns=OUTPUT_COLUMNS)
            ti = to_ = tc = tth = 0
        job_finished_at = dt.datetime.now()
        tot_in += ti; tot_out += to_; tot_cached += tc; tot_thoughts += tth

        on_job_result(result_df, label)

        job_costs = compute_costs(ti, to_, tc, tth, model)
        cumulative_cost += job_costs["total_cost"]
        logger.info(f"[cost:{label}] this job: ${job_costs['total_cost']:.4f}  "
                    f"cumulative: ${cumulative_cost:.4f}  "
                    f"(in={ti:,} out={to_:,} cached={tc:,} thinking={tth:,})")
        append_job_cost(job_cost_path, {
            "run_id":           run_id,
            "job_number":       f"{phase}-{job_idx + 1}",
            "jobs_in_run":      n_jobs,
            "model":            model,
            "started_at":       job_started_at.isoformat(timespec="seconds"),
            "finished_at":      job_finished_at.isoformat(timespec="seconds"),
            "duration_sec":     int((job_finished_at - job_started_at).total_seconds()),
            "rows":             len(job_df),
            "batches":          batch_hi - batch_lo,
            "rows_per_batch":   rows_per_batch,
            "input_tokens":     ti,
            "output_tokens":    to_,
            "cached_tokens":    tc,
            "thinking_tokens":  tth,
            "non_cached_input_cost": round(job_costs["non_cached_input_cost"], 6),
            "cached_input_cost":     round(job_costs["cached_input_cost"], 6),
            "output_cost":           round(job_costs["output_cost"], 6),
            "thinking_cost":         round(job_costs["thinking_cost"], 6),
            "total_cost":            round(job_costs["total_cost"], 6),
            "cumulative_cost":       round(cumulative_cost, 6),
        })

        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
                logger.info(f"[cleanup] deleted uploaded file {uploaded.name}")
            except Exception as ex:
                logger.warning(f"[cleanup] could not delete uploaded file: {ex}")
        try:
            os.remove(jsonl_path)
            logger.info(f"[cleanup] removed {jsonl_path}")
        except Exception as ex:
            logger.warning(f"[cleanup] could not remove {jsonl_path}: {ex}")

        if job_idx < n_jobs - 1:
            logger.info("[wait] sleeping 5s before next job")
            time.sleep(5)

    return (tot_in, tot_out, tot_cached, tot_thoughts), cumulative_cost


def process(keywords_path: str, categories_path: str, output_path: str,
            model: str = MODEL,
            rows_per_batch: int = ROWS_PER_BATCH,
            max_requests_per_job: int = MAX_REQUESTS_PER_JOB,
            rows_to_process: int | None = None,
            shard: str | None = None,
            retry_failed: int = RETRY_FAILED,
            retry_no_match: int = RETRY_NO_MATCH,
            cache_path: str | None = CACHE_PATH):
    api_key = GEMINI_API_KEY
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY at the top of this file")
    logger.info(f"[config] model={model}  rows_per_batch={rows_per_batch}  "
                f"max_requests_per_job={max_requests_per_job}  rows_to_process={rows_to_process}")

    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        logger.info(f"[config] created output folder {out_dir}")

    logger.info(f"[load] reading categories {categories_path}")
    catalog, id_to_path = read_categories(categories_path)
    system_prompt = build_system_prompt(catalog)
    # No-match retry passes use a leniency-nudged prompt (falls back to the normal prompt
    # if the nudge is empty), so the re-ask actually differs from the first attempt.
    system_prompt_nomatch = build_system_prompt(catalog, extra=NO_MATCH_RETRY_NUDGE) \
        if NO_MATCH_RETRY_NUDGE else system_prompt
    logger.info(f"[prompt] system instruction is {len(system_prompt):,} chars "
                f"({len(catalog):,} categories)")

    logger.info(f"[load] reading keywords {keywords_path}")
    df = read_keywords(keywords_path)
    logger.info(f"[load] {len(df):,} unique keywords")

    shard_parsed = parse_shard(shard)
    if shard_parsed:
        i, n = shard_parsed
        total = len(df)
        base, extra = divmod(total, n)
        sizes = [base + (1 if k < extra else 0) for k in range(n)]
        lo = sum(sizes[:i - 1])
        hi = lo + sizes[i - 1]
        df = df.iloc[lo:hi].reset_index(drop=True)
        logger.info(f"[shard] took shard {i}/{n}: rows [{lo:,}:{hi:,}]  -> {len(df):,} rows")

    existing_df = None
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path, dtype=str, keep_default_na=False)
        logger.info(f"[resume] found existing output with {len(existing_df):,} rows")
        if "keyword" in existing_df.columns and "rank" in existing_df.columns:
            # Smart resume: a keyword is "done" only if it has a row with rank >= 0
            # (a real match or an explicit no-match). Keywords present ONLY as failure
            # sentinels (rank < 0) are re-processed, and their stale failure rows are
            # dropped from the carried-over output so they don't linger or duplicate.
            retry_old = failed_keys(existing_df)
            done_keys = set(existing_df["keyword"].astype(str)) - retry_old
            existing_df = existing_df[~existing_df["keyword"].astype(str).isin(retry_old)].reset_index(drop=True)
            mask = ~df["keyword"].astype(str).isin(done_keys)
            n_skip = (~mask).sum()
            df = df[mask].reset_index(drop=True)
            logger.info(f"[resume] skipped {n_skip:,} done keywords; "
                        f"re-trying {len(retry_old):,} previously-failed; {len(df):,} to process")
        else:
            logger.warning("[resume] existing file missing 'keyword'/'rank' column; not skipping anything")

    # Persistent cross-run cache (separate from output_path): drop keywords already mapped in
    # the cache so they are NOT re-sent to the LLM, reusing their cached rows in the output.
    prev_cache = read_cache(cache_path) if cache_path else None
    cache_hit_rows = None
    if prev_cache is not None and len(df):
        hits = mapped_keys(prev_cache) & set(df["keyword"].astype(str))
        if hits:
            cache_hit_rows = prev_cache[prev_cache["keyword"].astype(str).isin(hits)].reset_index(drop=True)
            df = df[~df["keyword"].astype(str).isin(hits)].reset_index(drop=True)
            logger.info(f"[cache] reused {len(hits):,} keyword(s) from cache; {len(df):,} left to process")

    if len(df) == 0:
        logger.info("[load] nothing left to process - exiting")
        seed = [f.reindex(columns=OUTPUT_COLUMNS) for f in (existing_df, cache_hit_rows)
                if f is not None and len(f)]
        if seed:
            seeded = pd.concat(seed, ignore_index=True)
            for col in ("rank", "category_id", "relevancy_score"):
                seeded[col] = pd.to_numeric(seeded[col], errors="coerce").astype("Int64")
            seeded.to_csv(output_path, index=False)
            logger.info(f"[flush:cache-only] wrote {len(seeded):,} rows -> {output_path}")
            write_final_output(seeded, output_path)
            update_cache(cache_path, seeded, prev_cache)
            return seeded, seeded
        return existing_df, existing_df

    if rows_to_process is not None:
        df = df.head(rows_to_process).reset_index(drop=True)
        logger.info(f"[load] capped to first {rows_to_process} new keywords")

    logger.info(f"[load] final shape: {df.shape}")

    client = genai.Client(api_key=api_key)
    tot_in = tot_out = tot_cached = tot_thoughts = 0
    cumulative_cost = 0.0
    run_id = dt.datetime.now().strftime("%Y%m%dT%H%M%S")

    # Small-catalog batch amortization: the system prompt (instructions + catalog) is re-sent
    # on every request. For a small catalog, pack more keywords per request so that small
    # prefix is sent fewer times. (Implicit caching still applies to the inline prompt.)
    est_tokens = len(system_prompt) // 4
    effective_rpb = rows_per_batch
    if est_tokens < SMALL_CATALOG_TOKEN_THRESHOLD and SMALL_CATALOG_ROWS_PER_BATCH > rows_per_batch:
        effective_rpb = SMALL_CATALOG_ROWS_PER_BATCH
        logger.info(f"[batch] small catalog (~{est_tokens:,} tok < {SMALL_CATALOG_TOKEN_THRESHOLD:,}) "
                    f"— using rows_per_batch={effective_rpb} (was {rows_per_batch})")

    base = os.path.splitext(output_path)[0]
    job_cost_path = f"{base}_job_costs.csv"
    logger.info(f"[config] per-job cost log: {job_cost_path}")

    # Start output from whatever is already on disk (stale failure rows already dropped above)
    # plus any rows reused from the persistent cache.
    seed = [f.reindex(columns=OUTPUT_COLUMNS) for f in (existing_df, cache_hit_rows)
            if f is not None and len(f)]
    out_df = pd.concat(seed, ignore_index=True) if seed else pd.DataFrame(columns=OUTPUT_COLUMNS)

    file2 = None

    def flush(label: str):
        out = out_df.copy()
        for col in ("rank", "category_id", "relevancy_score"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        out.to_csv(output_path, index=False)
        logger.info(f"[flush:{label}] wrote {len(out):,} rows -> {output_path}")
        return out

    def append_and_flush(result_df, label):
        nonlocal out_df, file2
        out_df = pd.concat([out_df, result_df.reindex(columns=OUTPUT_COLUMNS)], ignore_index=True)
        file2 = flush(label)

    def accumulate(tokens):
        nonlocal tot_in, tot_out, tot_cached, tot_thoughts
        a, b, c, d = tokens
        tot_in += a; tot_out += b; tot_cached += c; tot_thoughts += d

    # Persist reused cache rows to disk before any LLM call so they survive a crash.
    if cache_hit_rows is not None and len(cache_hit_rows):
        file2 = flush("cache")

    # Main pass
    tokens, cumulative_cost = run_batches(
        client, df, model, effective_rpb, max_requests_per_job, system_prompt,
        id_to_path, output_path, run_id, job_cost_path, cumulative_cost,
        phase="main", on_job_result=append_and_flush)
    accumulate(tokens)

    # In-run retry of failed rows: re-process keywords that came back as failure
    # sentinels (rank < 0), dropping their stale rows first. Up to `retry_failed` passes.
    for attempt in range(1, retry_failed + 1):
        fk = failed_keys(out_df)
        if not fk:
            break
        logger.info(f"[retry {attempt}/{retry_failed}] re-processing {len(fk):,} failed keyword(s)")
        out_df = out_df[~out_df["keyword"].astype(str).isin(fk)].reset_index(drop=True)
        retry_df = pd.DataFrame({"keyword": sorted(fk)})
        tokens, cumulative_cost = run_batches(
            client, retry_df, model, effective_rpb, max_requests_per_job, system_prompt,
            id_to_path, output_path, run_id, job_cost_path, cumulative_cost,
            phase=f"retry{attempt}", on_job_result=append_and_flush)
        accumulate(tokens)

    # In-run retry of no-match keywords: re-process keywords that came back rank==0,
    # using the leniency-nudged prompt so the re-ask differs from the first attempt.
    for attempt in range(1, retry_no_match + 1):
        nm = nomatch_keys(out_df)
        if not nm:
            break
        logger.info(f"[nomatch {attempt}/{retry_no_match}] re-processing {len(nm):,} no-match keyword(s)")
        out_df = out_df[~out_df["keyword"].astype(str).isin(nm)].reset_index(drop=True)
        retry_df = pd.DataFrame({"keyword": sorted(nm)})
        tokens, cumulative_cost = run_batches(
            client, retry_df, model, effective_rpb, max_requests_per_job, system_prompt_nomatch,
            id_to_path, output_path, run_id, job_cost_path, cumulative_cost,
            phase=f"nomatch{attempt}", on_job_result=append_and_flush)
        accumulate(tokens)

    if file2 is None:
        file2 = flush("final")

    still_failed = failed_keys(file2)
    if still_failed:
        logger.warning(f"[retry] {len(still_failed):,} keyword(s) still failed after "
                       f"{retry_failed} retr{'y' if retry_failed == 1 else 'ies'}: kept as rank=-1")
    still_nomatch = nomatch_keys(file2)
    if still_nomatch:
        logger.info(f"[nomatch] {len(still_nomatch):,} keyword(s) still no-match after "
                    f"{retry_no_match} retr{'y' if retry_no_match == 1 else 'ies'}: kept as rank=0")

    matched = file2[pd.to_numeric(file2["rank"], errors="coerce") >= 1]
    nomatch = file2[pd.to_numeric(file2["rank"], errors="coerce") == 0]
    logger.info(f"[summary] {len(matched):,} (keyword,category) assignments; "
                f"{len(nomatch):,} no-match keywords")
    valid = file2[pd.to_numeric(file2["relevancy_score"], errors="coerce") >= 0]
    if len(valid):
        logger.info("[score] relevancy_score distribution:")
        bins = [0, 10, 30, 50, 70, 80, 95, 101]
        labels = ["0-9", "10-29", "30-49", "50-69", "70-79", "80-94", "95-100"]
        rs_buckets = pd.cut(pd.to_numeric(valid["relevancy_score"]), bins=bins, labels=labels, right=False)
        logger.info("\n" + rs_buckets.value_counts().sort_index().to_string())

    print_cost_summary(tot_in, tot_out, tot_cached, tot_thoughts, model)

    # Transform the mapping result into the classify-input schema (final_output.csv/.tsv).
    write_final_output(file2, output_path)

    # Fold this run's newly-mapped keywords into the persistent cache for future runs.
    update_cache(cache_path, file2, prev_cache)
    return out_df, file2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("keywords", nargs="?", default=KEYWORDS_PATH,
                   help=f"search_query TSV with a 'keyword' column (default: {KEYWORDS_PATH})")
    p.add_argument("categories", nargs="?", default=CATEGORIES_PATH,
                   help=f"categories TSV with hierarchical category_l* columns (default: {CATEGORIES_PATH})")
    p.add_argument("output", nargs="?", default=OUTPUT_PATH,
                   help=f"output CSV path, long format (default: {OUTPUT_PATH})")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--max_requests_per_job", type=int, default=MAX_REQUESTS_PER_JOB)
    p.add_argument("--rows_per_batch", type=int, default=ROWS_PER_BATCH)
    p.add_argument("--rows_to_process", type=int, default=None)
    p.add_argument("--retry_failed", type=int, default=RETRY_FAILED,
                   help="Number of in-run retry passes over failed (rank=-1) keywords")
    p.add_argument("--retry_no_match", type=int, default=RETRY_NO_MATCH,
                   help="Number of in-run retry passes over no-match (rank=0) keywords")
    p.add_argument("--shard", type=str, default=None,
                   help="Process only one shard of the deduped keywords, e.g. '1/4'")
    p.add_argument("--cache_file", type=str, default=CACHE_PATH,
                   help=f"Persistent keyword->category cache, separate from output (default: {CACHE_PATH})")
    p.add_argument("--no_cache", action="store_true",
                   help="Disable the persistent cache (no reuse, no writing)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    process(args.keywords, args.categories, args.output, args.model,
            rows_per_batch=args.rows_per_batch,
            max_requests_per_job=args.max_requests_per_job,
            rows_to_process=args.rows_to_process,
            shard=args.shard,
            retry_failed=args.retry_failed,
            retry_no_match=args.retry_no_match,
            cache_path=None if args.no_cache else args.cache_file)


if __name__ == "__main__":
    main()
