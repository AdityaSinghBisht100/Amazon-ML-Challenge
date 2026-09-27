# Business Entity Resolution

The implementation is divided into one package per pipeline stage. Stage 0 is
implemented in `src/stage_0/` and performs streamed ingestion plus the data
contract checks required by `IMPLEMENTATION_PLAN.md`.

## Environment

From this directory:

```bash
python -m pip install -r requirements.txt
```

## Stage 0: ingestion and data checks

Run one split or both splits:

```bash
python -m src.run_pipeline --config configs/default.yaml --split train --stages 0
python -m src.run_pipeline --config configs/default.yaml --split test --stages 0
python -m src.run_pipeline --config configs/default.yaml --split all --stages 0
```

Use `--force` to replace existing Stage 0 artifacts. The command writes:

- `data/interim/{split}_s{1,2,3}.parquet`
- `data/interim/stage_0_{split}_report.json`

Every Parquet record has the contract:

`entity_id, source, name_raw, addr_raw, country`

The report contains row counts, empty-name/address rates, name-script profiles,
countries, a SHA-256 configuration hash, and (for train) ground-truth integrity
and cross-country-link statistics. A report is written only after all checks
pass. Parquet files are first written to temporary files and atomically moved
into place.

Run the unit tests with:

```bash
python -m pytest src/tests -q
```

## Stage 1: normalization and enrichment

Run train first because it creates the transliteration-token dictionary strictly
from training links. Progress is printed every five seconds with per-source and
overall row counts, throughput, and ETA.

```powershell
python -u -m src.run_pipeline --config configs/default.yaml --split train --stages 1
python -u -m src.run_pipeline --config configs/default.yaml --split test --stages 1
```

Stage 1 writes `data/interim/{split}_norm.parquet`, a JSON report for each
split, and `train_transliteration_tokens.json`. The configured eight CPU worker
processes can be changed with `stage_1.workers` in `configs/default.yaml`.

Important boundaries recorded in each report: address components are heuristic;
domain-host extraction happens here but candidate-aware domain segmentation is
deferred to pair features; explicit Indic transliteration covers Devanagari and
Kannada, with `anyascii` as the fallback.

## Stage 2: multi-blocker candidate generation

Stage 2 consumes `data/interim/{split}_norm.parquet` and writes:

```text
data/candidates/{split}_pairs.parquet
data/candidates/stage_2_{split}_report.json
```

The implemented blockers are deterministic exact/phonetic/address keys, sparse
character 3–4 gram TF-IDF retrieval, and address-only TF-IDF. Work is divided by
open-set country and candidate source; address retrieval is further divided by
parsed state to stay within local memory. Blocker outputs are unioned and
deduplicated, then capped at 30 candidates per S1 with exact-key hits receiving
priority. Train reports include overall/per-country pair completeness, candidate
distribution, reduction ratio, and coverage by blocker.

Run train first and inspect its acceptance metrics before generating test pairs:

```powershell
python -u -m src.run_pipeline --config configs/default.yaml --split train --stages 2 2>&1 |
    Tee-Object -FilePath "..\..\data\candidates\stage_2_train_console.log"

python -u -m src.run_pipeline --config configs/default.yaml --split test --stages 2 2>&1 |
    Tee-Object -FilePath "..\..\data\candidates\stage_2_test_console.log"
```

At least 4 GiB of available RAM is required before sparse retrieval starts. The
dense blocker is disabled by default for the local 4 GB GPU/16 GB RAM machine.
It can be enabled only when a real `{split}_dense_edges.parquet` artifact with
`s1_id, cand_id, ann_cos, ann_rank` is supplied; missing ANN results are never
fabricated. If train pair completeness misses the configured threshold, the
report sets `acceptance_passed: false` so the blocker can be tuned before Stage 3.

## Stage 3: pair feature engineering

Stage 3 requires Stage 2 candidate files at:

```text
data/candidates/train_pairs.parquet
data/candidates/test_pairs.parquet
```

Required columns are `s1_id` and `cand_id`. Supported Stage 2 signal columns are
`blocker_mask`, `tfidf_score`, `ann_cos`, and `ann_rank`; absent optional signals
are explicitly filled with zero and recorded in the report. Train labels are
derived from `train_ground_truth.tsv` unless Stage 2 already supplies `label`.

Run train and test independently:

```powershell
python -u -m src.run_pipeline --config configs/default.yaml --split train --stages 3
python -u -m src.run_pipeline --config configs/default.yaml --split test --stages 3
```

The stage performs out-of-core joins with DuckDB, calculates 176 fixed numeric
features, reports progress and ETA, rejects duplicate or invalid pairs, checks
every numeric value for NaN/Inf, and writes:

```text
data/features/{split}_name_idf.parquet
data/features/{split}_feat.parquet
data/features/stage_3_{split}_report.json
```

The features include multiple name/address similarities, alias maxima,
legal-form and parsed-component conflicts, domain/phonetic overlap, S1-token IDF
rarity, missingness, blocker signals, and bidirectional competition/rank margins.
Country identity is deliberately excluded; only a country-equality flag is used.
