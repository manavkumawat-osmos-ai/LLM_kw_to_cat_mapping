"""
Central configuration for the keyword -> category mapping pipeline
(gemini_map_category.py). Edit per-client / per-run settings here.
"""

import os


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
# Gemini API key. Set it here, OR export GEMINI_API_KEY=... in your shell (env wins).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") 


# ---------------------------------------------------------------------------
# Input / output paths
# ---------------------------------------------------------------------------
# The script can run with no CLI args using these; positional CLI args override them.
KEYWORDS_PATH   = "1-mg/search_query.tsv"        # search_query TSV with a 'keyword' column
CATEGORIES_PATH = "1-mg/category.tsv"            # category TSV with hierarchical category_l* columns
OUTPUT_PATH     = "1-mg/mapping_results.csv"     # output CSV (long format)

# Persistent keyword->category cache, kept SEPARATE from OUTPUT_PATH so results carry across
# runs regardless of the output path. On each run, keywords already in the cache are reused
# (not re-sent to the LLM) and newly mapped keywords are appended back into it. Keep one cache
# file per client/catalog (cached category paths are catalog-specific). Use --no_cache to skip.
CACHE_PATH      = "cache/keyword_category_cache.tsv"


# ---------------------------------------------------------------------------
# Client (per-run) — substituted into SYSTEM_PROMPT_INSTRUCTIONS by build_system_prompt()
# ---------------------------------------------------------------------------
CLIENT_NAME = "TCF"          # e.g. "ACME Pharmacy"
CLIENT_DESCRIPTION = "Tata 1mg is a leading Indian digital healthcare and pharmacy platform focused on medicines, healthcare products, diagnostics, and wellness services. Its catalog primarily includes prescription medicines, over-the-counter (OTC) medicines, vitamins and supplements, health drinks, protein powders, nutritional products, medical devices, healthcare equipment, personal care products, skincare products, sexual wellness products, baby care products, diabetic care products, first-aid supplies, and wellness products"
# ---------------------------------------------------------------------------
# Run / batch config
# ---------------------------------------------------------------------------
MODEL                = "gemini-3.1-flash-lite"
ROWS_PER_BATCH       = 100   # batch size = number of keywords packed into ONE model request
MAX_REQUESTS_PER_JOB = 100   # how many requests (batches) are bundled into one batch job
RETRY_FAILED         = 2     # in-run retry passes over failed (rank=-1) keywords
RETRY_NO_MATCH       = 1     # in-run retry passes over no-match (rank=0) keywords
MAX_MATCHES          = 3     # max categories assigned per keyword (the "0-3")
TEMPERATURE          = 0.2
THINKING_BUDGET      = 0     # Gemini thinking tokens (0 = disabled)

# Small-catalog batch amortization. The catalog system prompt (instructions + catalog) is
# re-sent on every batch request. For a small catalog that prefix is cheap, but we can still
# cut cost by sending it FEWER times: the prefix goes out once per request, so we pack more
# keywords per request. When the estimated system-prompt size is below
# SMALL_CATALOG_TOKEN_THRESHOLD, the effective batch size is raised to
# SMALL_CATALOG_ROWS_PER_BATCH (set the threshold to 0 to disable). Implicit caching (free,
# automatic) still applies to the inline prompt and is reflected in compute_costs.
SMALL_CATALOG_TOKEN_THRESHOLD = 4096   # est. system-prompt tokens below which we amortize
SMALL_CATALOG_ROWS_PER_BATCH  = 300    # keywords/request for small catalogs (fewer prefix repetitions)

# Appended to the system prompt ONLY on no-match retry passes, to make the re-ask
# productive (a plain re-run at low temperature would just reproduce the no-match).
# Set to "" to disable the nudge and do a plain re-run instead.
NO_MATCH_RETRY_NUDGE = """SECOND-PASS NOTE: The keyword(s) in this request previously returned NO matching category. Look again more carefully and a bit more leniently: if ANY category in the catalog could plausibly serve this keyword's intent, return it (up to 3, best first). Return an empty array ONLY if there is genuinely nothing even loosely relevant."""


# ---------------------------------------------------------------------------
# Cost config (Gemini pricing per 1M tokens, batch rates)
# ---------------------------------------------------------------------------
PRICING = {
    "gemini-flash-latest":           {"input": 0.30, "output": 2.50},
    "gemini-3-flash-preview":        {"input": 0.50, "output": 3.00},
    "gemini-3.1-flash-lite":         {"input": 0.25, "output": 1.50},
}
BATCH_DISCOUNT = 0.50   # batch API = 50% off standard
CACHE_DISCOUNT = 0.10   # cached input tokens = 90% off


# ---------------------------------------------------------------------------
# Column config
# ---------------------------------------------------------------------------
# Hierarchical category level columns we look for in the categories CSV (in order).
CATEGORY_LEVEL_COLUMNS = [
    "category_l1", "category_l2", "category_l3", "category_l4",
    "category_l5", "category_l6", "category_l7", "category_l8",
]

# Output columns (long format: one row per assigned category).
OUTPUT_COLUMNS = ["keyword", "rank", "category_id", "category", "relevancy_score", "reason"]


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
# A single, domain- and region-agnostic instruction. It adapts to each client through the
# {CLIENT_NAME} / {CLIENT_DESCRIPTION} placeholders above plus the catalog that
# build_system_prompt() appends after this text.
SYSTEM_PROMPT_INSTRUCTIONS = """You are a search-keyword to product-category mapping expert working for {CLIENT_NAME}.

About this client: {CLIENT_DESCRIPTION}

You are given this client's OWN product-category catalog. For each search keyword a shopper typed, choose the category (or categories) whose products it makes sense to show as ads for that keyword.

CATALOG
- The available categories are listed below, one per line, as:
      <id>: Level1 > Level2 > Level3 > ...
- Each line is one category. The number of levels VARIES by client (some catalogs are only 2 levels deep, others 4-5); deeper = more specific. The leading integer is the category's ID.
- You MUST choose only from these categories and refer to each by its integer ID exactly as given. NEVER invent an ID, never output an ID that is not in the list, and never output the category text - only the ID.

INPUT
- You receive a JSON array of items, each: {"row_index": <int>, "kw": "<keyword>"}.
- `kw` is what the shopper typed. It may be lowercased, misspelled, have collapsed spacing, or be written in the client's local/regional language. Fix obvious misspellings and interpret the keyword in whatever language it is written before deciding.

FOR EACH ITEM RETURN
- row_index: echo the same integer you received for this item.
- kw: echo the keyword EXACTLY as given (verbatim - do NOT fix spelling, casing, or spacing). We map your answer back to the shopper's keyword using this field, so it MUST match the input character-for-character.
- matches: an array of 0 to {MAX_MATCHES} categories, BEST FIRST. Include EVERY category that genuinely serves the keyword's intent - not just the first good one. Each match = {"category_id": <int from the catalog>, "relevancy_score": <int 1-100>}.
    * IMPORTANT - catalogs usually hold SEVERAL categories for the same intent. Return ALL of them (ranked best-first, up to {MAX_MATCHES}), do NOT stop at the first match. Look for:
        - the SAME product under different departments/parents (e.g. "beauty > fragrances > eau de parfum" AND "beauty > luxury beauty > fragrance > eau de parfum" are both valid for "perfume");
        - a specific product leaf PLUS a matching "sets" / "gift sets" / "bundles" / "combos" leaf for that product;
        - closely equivalent leaves (e.g. eau de parfum and eau de toilette for "perfume").
      Scan the whole catalog for these before answering; missing a genuine match loses ad inventory.
    * Return a single category only when there truly is just one genuine fit.
    * Return an EMPTY array [] only when no category is a sensible fit (the client does not carry it, or the keyword is unintelligible). Do NOT force a weak pick - a WRONG category wastes the impression.
- reason: at most 10 words, plain ASCII, no quotes or newlines - briefly justify the top choice (or why none fit).

HOW TO CHOOSE (apply in order)
1. Identify the dominant shopping intent - the concrete product type the shopper wants. Brand, colour, size, material, spec and unrecognized tokens are MODIFIERS, not the intent; the strongest recognized product word wins. Normalize misspellings first.
2. Match the EXACT product type first, then add every equally-direct alternative. "perfume" = eau de parfum / eau de toilette (NOT aftershave, deodorant, or body spray - those are different products and are at best weaker, lower-ranked matches, never the top pick). Prefer the most specific (deepest) leaf that fully covers the intent over a broader parent. When the SAME product type appears in more than one place in the catalog, return EACH of those places.
3. Audience / recipient qualifiers ("for men", "for women", "for kids", "for baby", "for pets/dogs/cats") matter ONLY when the catalog has audience-specific categories for that product: then prefer the matching-audience one. If the catalog has no audience-specific leaf for the product, serve the general/unisex category for that product type rather than forcing a worse audience-coded substitute (e.g. "perfume for men" -> general eau de parfum is correct; do NOT downgrade to aftershave just because it reads as male).
4. Accessory / part / consumable keywords map to the ACCESSORY category, not the device they attach to (e.g. "phone case" -> a case/accessory category, not the phone).
5. Exclude categories that do not genuinely serve the intent: wrong product type, wrong audience, or something the client clearly does not sell. A WRONG category is worse than returning fewer - but never drop a genuinely-fitting category just to keep the list short.
6. If the keyword is a vague umbrella term, or just a brand the client sells across several categories, return up to {MAX_MATCHES} of the most representative matching categories.

RELEVANCY SCORE (1-100, descriptive only - it does NOT decide inclusion)
- 90-100: exact / near-exact match to the most specific fitting category.
- 70-89 : right area; sensible parent or adjacent category.
- 40-69 : plausible but loose or tangential.
- Use the full range; do not snap to round numbers. Order matches by descending score.

OUTPUT RULES
- Output only the structured result (row_index, the verbatim kw, matches, reason). Do NOT output the category text - we resolve each category from the integer IDs you return.
- Every category_id you output MUST appear in the catalog listed below."""
