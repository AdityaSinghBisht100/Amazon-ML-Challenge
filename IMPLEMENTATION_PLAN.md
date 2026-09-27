# Business Entity Resolution: Implementation Plan

ML Challenge 2026. Match every Source 1 (S1) business to its records in Source 2 (S2) and Source 3 (S3).
Scored by **macro F0.5** per S1 entity, with singletons included.

> Diagrams are written in Mermaid. They render on GitHub, in VS Code (with the *Markdown Preview Mermaid Support* extension), and in most Markdown  viewers.

---

## Table of Contents

1. [Problem Summary](#1-problem-summary)
2. [What the Data Shows](#2-what-the-data-shows-measured)
3. [Design Principles](#3-design-principles)
4. [End-to-End Architecture](#4-end-to-end-architecture)
5. [Stage 0: Ingestion & Data Checks](#stage-0--ingestion--data-checks)
6. [Stage 1: Normalisation & Enrichment](#stage-1--normalisation--enrichment)
7. [Stage 2: Multi-Blocker Candidate Generation](#stage-2--multi-blocker-candidate-generation)
8. [Stage 3: Pair Feature Engineering](#stage-3--pair-feature-engineering)
9. [Stage 4: Stage-A Matcher (LightGBM)](#stage-4--stage-a-matcher-lightgbm)
10. [Stage 5: Stage-B Matcher (Cross-Encoder)](#stage-5--stage-b-matcher-cross-encoder)
11. [Stage 6: Collective / Stacking Matcher](#stage-6--collective--stacking-matcher)
12. [Stage 7: Optional LLM Judge](#stage-7--optional-llm-judge)
13. [Stage 8: Calibration, Assignment & F0.5 Decoding](#stage-8--calibration-assignment--f05-decoding)
14. [Stage 9: Output, Validation & Packaging](#stage-9--output-validation--packaging)
15. [Model Registry (Hugging Face)](#15-model-registry-hugging-face)
16. [Libraries](#16-libraries)
17. [Validation Protocol](#17-validation-protocol)
18. [Compute & Scale Budget](#18-compute--scale-budget)
19. [Code Layout](#19-code-layout)
20. [Milestones](#20-milestones)
21. [Risks & Mitigations](#21-risks--mitigations)
22. [Fair-Play Compliance](#22-fair-play-compliance)
23. [References](#23-references)

---

## 1. Problem Summary

- **Input:** three TSV sources of business records (`entity_id`, `business_name`, `business_address`, `country`). No ID is shared across sources.
  - **S1** is deduplicated and serves as the reference.
  - **S2 and S3** are noisy copies of S1 businesses, plus distractor records.
- **Output:** for each S1 entity, the set of S2/S3 IDs that refer to the same real business. The set can be empty.
- **Task type:** clean-to-dirty **record linkage** (entity resolution) against a reference source.
- **Metric:** per S1 entity,
  `F0.5 = 1.25·P·R / (0.25·P + R)`,
  averaged over **all** S1 entities.
  - A singleton scores **1.0** if you predict nothing and **0.0** if you predict anything.
  - Precision counts about twice as much as recall. Adding one wrong ID to a correct set of 3 drops the score to 0.79. Missing one of 3 drops it only to about 0.91.
- **Constraints:**
  - The final model must be MIT or Apache-2.0 licensed and have **≤ 8B parameters**.
  - No external data lookup: no geocoding, registries, or ER APIs.
  - The **France** country label appears **only in test**.
- **Deliverables:**
  - `output/matching_results.tsv` (scored)
  - `output/candidate_pairs.tsv` (the exact set the model scores)
  - `code/business_entity_resolution/` (src, README, requirements)
  - `Documentation_template.md`

---

## 2. What the Data Shows (measured)

| Fact | Value | Consequence |
|---|---|---|
| Train size | 2,206,821 S1 · 5,034,616 S2 · 5,285,603 S3 | All pairs ≈ 10¹³ → **blocking is mandatory** |
| Test size | 1,732,544 S1 · 4,887,273 S2 · 5,082,316 S3 | Inference must handle ~40–50M candidate pairs |
| Matches per S1 | 0: 123,247 (5.6%) · 1: 119,157 · 2: 375,212 · **3: 530,841 · 4: 484,115** · 5: 321,957 · 6: 164,868 · 7: 63,968 · 8+: 23,456 | Output is a **set**, usually 2–6 IDs |
| Total links vs unique linked IDs | 7,638,365 = 7,638,365 | **Each S2/S3 record belongs to at most one S1.** This is a hard assignment constraint |
| S2/S3 records linked to anything | ~73–75% | ~25% are distractors or orphans, which make hard negatives |
| Non-ASCII names | S2 15% (train) / 19% (test); S3 11.5% / 14.5% | Devanagari and Kannada names need **transliteration** |
| Empty addresses | S2/S3 ≈ 3% | The model must handle a missing field |
| Countries | Train: US, India. Test: US 663k, India 810k, **France 259k** S1 | ~15% of test is **zero-shot**. Features must be country-agnostic |

### Observed noise patterns (from real matched groups)

| Kind | Examples |
|---|---|
| Name word reordering | `Inc. Clear Consumer Global`, `Indo Limited Private Industries`, `PC Vivero & Echeverry` |
| Name typos | `Écheevrr`, `Patti-Mfy`, `Tetlecommunication` |
| Legal suffix noise | `Corporation`, `Pvt.`, `Private Limited`, `SARL`, `SAS`, `EURL`, `SCI` |
| Domain-as-name | `ANCHORSMARTCOMMUNITIES.COM`, `sjdcement.com`, `cementprivate.com` |
| **Completely different name** (DBA / former name) | `Beloumbra`, `Rizanex f/k/a Clear Consumer Global Inc.` |
| Junk / tags | `-- Holloway…`, `<< Team Ecole`, `[Services]`, `[EURL]` |
| Native script | `ಇಂಡೋ ಇಂಡಸ್ಟ್ರೀಸ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್`, `राम मार्केटिंग प्राइवेट लिमिटेड` |
| Address abbreviations and case | `105 ELM ST`, `Antioch Rd`, `63 R. DE DIEPPE`, `77 AV LEON JOUHAUX` |
| State representation | `IL` / `Illinois`, `KA` / `Karnataka` / `ಕರ್ನಾಟಕ`, `DL` / `दिल्ली` |
| Component reordering | `Virginia, Franklin County, 1129 Antioch Road`, `TN, WOODSTONE DR, KINGSPORT` |
| Missing / extra parts | Missing house number; extra `PMB 6707`, `Unit UNIT 3205`, `#551`; city typo `MARCELULS` |

**Takeaways:**
- The address sometimes carries the whole match (DBA and domain-name cases).
- The name alone is never enough, because generic names like `Summit Inc` repeat.

---

## 3. Design Principles

1. **Recall comes from blocking; precision comes from matching and decoding.** Measure each stage separately.
2. **Use country-agnostic signals.** Never one-hot or hard-code `{US, India}`. Treat `country` only as an open-set partition key.
3. **Keep every training prediction out-of-fold** (GroupKFold by S1) so that stacking and calibration are honest.
4. **Exploit structure:**
   - Each S2/S3 record has at most one owner.
   - True matches for the same S1 look like each other.
5. **Decode for the metric.** Pick each S1's output set by maximising expected F0.5, and include the empty-set option.
6. **Put cheap models first and expensive ones last.** LightGBM scores everything, the cross-encoder scores the uncertain band, and an LLM (optional) scores only the hardest ~1%.
7. **Make every stage reproducible.** Each stage writes Parquet, records a config hash, and is deterministic under a fixed seed.

---

## 4. End-to-End Architecture

### 4.1 Pipeline overview

```mermaid
flowchart TD
    A["Raw TSVs<br/>S1 / S2 / S3 (+ ground truth for train)"] --> B["Stage 0<br/>Ingest & data checks<br/>(polars / DuckDB → Parquet)"]
    B --> C["Stage 1<br/>Normalise & enrich<br/>translit · legal form · address parse · aliases · domains"]
    C --> D1["Blocker a<br/>Exact / phonetic keys"]
    C --> D2["Blocker b<br/>Char n-gram TF-IDF top-k"]
    C --> D3["Blocker c<br/>Fine-tuned bi-encoder + FAISS ANN<br/>multilingual-e5 / bge-m3"]
    C --> D4["Blocker d<br/>Address-only keys"]
    D1 & D2 & D3 & D4 --> E["Stage 2 output<br/>UNION of candidates<br/>→ candidate_pairs.tsv"]
    E --> F["Stage 3<br/>Pair features (~150)"]
    F --> G["Stage 4<br/>Stage-A LightGBM → p_A"]
    G -->|"uncertain band<br/>0.05 &lt; p_A &lt; 0.98"| H["Stage 5<br/>Cross-encoder<br/>bge-reranker-v2-m3 → p_B"]
    G -->|"confident"| I
    H --> I["Stage 6<br/>Collective / stacking LightGBM → p_C"]
    I -->|"optional: hardest ~1%"| J["Stage 7<br/>LLM judge<br/>Qwen3-8B + LoRA"]
    I --> K
    J --> K["Stage 8<br/>Calibrate → one-owner assignment<br/>→ expected-F0.5 decoding"]
    K --> L["Stage 9<br/>matching_results.tsv<br/>+ validator + packaging"]
```

### 4.2 Training versus inference

```mermaid
flowchart LR
    subgraph TRAIN["Training universe (train_*.tsv)"]
        T1["Normalise"] --> T2["Block over FULL train S2/S3 pool"]
        T2 --> T3["Label candidates with ground truth"]
        T3 --> T4["GroupKFold (by S1) OOF:<br/>LightGBM-A → Cross-encoder → LightGBM-C"]
        T4 --> T5["Fit isotonic calibrator + tune decode offset<br/>on OOF predictions"]
    end
    subgraph TEST["Test universe (test_*.tsv)"]
        S1n["Normalise"] --> S2n["Block"] --> S3n["Features"] --> S4n["Models trained on ALL folds"] --> S5n["Calibrate + assign + decode"]
    end
    T4 -. "frozen models" .-> S4n
    T5 -. "calibrator + thresholds" .-> S5n
```

### 4.3 Artefact contract between stages

| Stage | Output artefact | Grain | Key columns |
|---|---|---|---|
| 0 | `data/interim/{split}_s{1,2,3}.parquet` | record | `entity_id, source, name_raw, addr_raw, country` |
| 1 | `data/interim/{split}_norm.parquet` | record | + `name_norm, name_core, name_translit, legal_form, aliases[], domain_tokens[], house_no, street, unit, locality, city, state_std, postcode, script` |
| 1b | `data/interim/{split}_emb.npy` + `ids.parquet` | record | fp16 embeddings (bi-encoder) |
| 2 | `data/candidates/{split}_pairs.parquet` | (s1, cand) | `s1_id, cand_id, blocker_mask, tfidf_score, ann_cos, ann_rank` |
| 3 | `data/features/{split}_feat.parquet` | (s1, cand) | ~150 numeric features (+ `label` on train) |
| 4 | `data/preds/{split}_pA.parquet` | (s1, cand) | `p_A` (OOF on train) |
| 5 | `data/preds/{split}_pB.parquet` | (s1, cand) subset | `p_B` |
| 6 | `data/preds/{split}_pC.parquet` | (s1, cand) | `p_C` |
| 8 | `output/matching_results.tsv` | s1 | `source1_entity_id, matched_entity_ids` |

---

## Stage 0: Ingestion & Data Checks

**Goal:** load 26M rows quickly and safely, and confirm the assumptions the rest of the pipeline relies on.

```mermaid
flowchart LR
    A["*.tsv<br/>sep='\t', quoting=NONE,<br/>dtype=str, keep empty"] --> B["polars.read_csv<br/>(or DuckDB read_csv)"]
    B --> C["Add source (S1/S2/S3)<br/>from ID prefix"]
    C --> D["Assertion suite"]
    D --> E["Parquet (zstd)"]
```

**Checks. Each one is a unit test and fails the run if violated.**
- `entity_id` values are unique within each file, and the prefix matches the file.
- Ground truth: every linked ID exists, and **each S2/S3 ID appears at most once** (train shows 7,638,365 links, all unique).
- **Cross-country links:** count GT pairs where the S1 and candidate countries differ. If there are 0, partitioning blocking by `country` is safe. If there are any, block within country and also add a small cross-country ANN pass.
- Profile the rates of empty names and addresses, and the script distribution per source and country.

**Tools:** `polars`, `duckdb`, `pyarrow`.

---

## Stage 1: Normalisation & Enrichment

**Goal:** turn noisy strings into canonical, comparable, parsed fields. This is the cheapest source of accuracy in the whole pipeline.

```mermaid
flowchart TD
    R["name_raw, addr_raw, country"] --> U["Unicode NFKC · casefold ·<br/>strip junk prefixes (--, <<, >>) ·<br/>collapse whitespace/punct"]
    U --> SC{"Script detect"}
    SC -->|"Devanagari / Kannada / other"| TR["Transliterate<br/>token dictionary (mined from train)<br/>→ indic-transliteration / IndicXlit<br/>→ anyascii fallback"]
    SC -->|"Latin"| AC["Accent fold copy<br/>(é→e) + keep original"]
    TR --> N
    AC --> N["Name pipeline"]
    N --> N1["Alias split: f/k/a · d/b/a · aka · bracket tags"]
    N1 --> N2["Legal form extract → legal_form<br/>(Inc, Corp, LLC, PC, Ltd, Pvt Ltd, LLP,<br/>SARL, SAS, SASU, EURL, SCI, SA, Cie …)"]
    N2 --> N3["name_core · name_sorted_tokens ·<br/>name_nospace · Double Metaphone keys"]
    N --> DM["Domain detect (*.com/.in/.fr)<br/>→ segment into tokens"]
    U --> AD["Address pipeline"]
    AD --> A1["Abbrev expansion dictionary<br/>St/Street · Rd/Road · Ave · Dr · Cir · Ct ·<br/>R./Rue · AV/Avenue · BD/Boulevard · Allée …"]
    A1 --> A2["Rule parser → house_no · unit/PMB/# ·<br/>street · locality · city · state · postcode"]
    A2 --> A3["State canonicalise:<br/>code ↔ full name ↔ native script<br/>(IL/Illinois, KA/Karnataka/ಕರ್ನಾಟಕ)"]
    A3 --> A4["Postcode: US ZIP5 · IN PIN6 · FR CP5<br/>(regex, country-agnostic fallback)"]
    N3 & DM & A4 --> O["{split}_norm.parquet"]
```

**Details**

| Component | Approach | Notes |
|---|---|---|
| Transliteration | 1) **Token dictionary mined from train**: align non-Latin S2/S3 names with their Latin S1 partner (same token count after legal-form removal) and count co-occurrences. 2) [`indic-transliteration`](https://github.com/indic-transliteration/indic_transliteration_py) (MIT) or [AI4Bharat IndicXlit](https://github.com/AI4Bharat/IndicXlit) (MIT). 3) [`anyascii`](https://github.com/anyascii/anyascii) (ISC) as the fallback | `प्राइवेट लिमिटेड` → `private limited`. The mined dictionary also covers state and city names in native script |
| Legal forms | Hand-written regex map for each language, stored as its own field | Compare the core name without the legal form, and compare the legal form separately |
| Aliases | Split on `f/k/a`, `fka`, `d/b/a`, `dba`, `aka`, `formerly`; strip `[...]` tags | Each alias becomes a comparison target (use the max similarity) |
| Domains | Detect a TLD, strip it, then segment the rest. Use the **candidate S1 name tokens** as the vocabulary during feature time (fully in-data), with a generic unigram segmenter as a fallback | `anchorsmartcommunities` → `anchor smart communities` |
| Address parsing | Regex/rule parser per pattern family. It should be country-agnostic: it detects numbers, units, and postcodes by shape | [`libpostal`](https://github.com/openvenues/libpostal) (MIT) is an optional offline alternative. Benchmark it against the rule parser on 10k train rows |
| Phonetics | Double Metaphone on name-core tokens (via the `jellyfish` / `metaphone` Python libraries) | Used for blocking keys and as features |

**Output:** `{split}_norm.parquet`.

**Unit tests:** about 200 golden examples drawn from the noise table in §2, including French strings.

---

## Stage 2: Multi-Blocker Candidate Generation

**Goal:** ≥ 99.5% pair recall at about 10–30 candidates per S1, computed within each country partition.

```mermaid
flowchart TD
    N["{split}_norm.parquet"] --> P["Partition by country<br/>(open set: US, India, France, …)"]
    P --> B1["(a) Key blocking<br/>• city|postcode + rarest name token<br/>• house_no + street token + city<br/>• Double Metaphone(name_core) + state"]
    P --> B2["(b) Sparse TF-IDF<br/>char 3–4-grams on name_core+addr_norm<br/>top-k=20 via sparse_dot_topn"]
    P --> B3["(c) Dense ANN<br/>fine-tuned bi-encoder → FAISS IVF-PQ/HNSW<br/>top-k=20 (cross-script, paraphrase)"]
    P --> B4["(d) Address-only<br/>TF-IDF on parsed address, top-k=10<br/>(DBA / renamed / domain names)"]
    B1 & B2 & B3 & B4 --> UN["UNION + dedupe<br/>blocker_mask bitfield per pair<br/>cap per S1 by best rank"]
    UN --> M["Metrics on train:<br/>pair completeness · reduction ratio ·<br/>cands/S1 · per-country · per-blocker marginal gain"]
    UN --> CP["candidate_pairs.tsv (test)"]
```

### 2.1 Bi-encoder for blocker (c)

| Item | Choice |
|---|---|
| Base model (primary) | [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) (MIT, 278M) |
| Stronger option | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT, 568M) |
| CPU-only / fast option | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (MIT, 118M) |
| Alternatives | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache-2.0), [`Alibaba-NLP/gte-multilingual-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) (Apache-2.0) |
| Input text | `query: {name_translit} \| {addr_norm}` for S1 and `passage: …` for S2/S3 (e5 convention) |
| Fine-tuning | `sentence-transformers`, **MultipleNegativesRankingLoss** (InfoNCE) on (S1, matched S2/S3) positives, plus **mined hard negatives** (top TF-IDF neighbours that are not matches). 1–2 epochs, max_len 64, fp16 |
| Index | `faiss` IVF4096,PQ64 (or HNSW32) per country, fp16 vectors: 10M × 768 × 2 B ≈ 15 GB, or ≈ 7.7 GB for the 384-d small model |

**Train/test hygiene:**
- Fine-tune the bi-encoder on train folds only.
- Train the blocker on folds 1..K−1 when producing OOF candidates for the stacking data. Or accept a small optimism bias for the blocker, and document which you chose.

### 2.2 Acceptance criteria
- Pair completeness ≥ 0.995 overall and ≥ 0.99 for every country, measured on train. For India, use leave-one-country-out as the stand-in for France.
- Mean candidates per S1 ≤ 30. Test pairs ≈ 1.73M × 25 ≈ 43M.
- `candidate_pairs.tsv` is **exactly** the set that Stage 4 scores. The README requires this.

---

## Stage 3: Pair Feature Engineering

**Goal:** about 150 country-agnostic numeric features per candidate pair.

```mermaid
flowchart LR
    C["pairs.parquet"] --> J["Join S1 norm + cand norm"]
    J --> F1["Name sims"]
    J --> F2["Address component sims"]
    J --> F3["Rarity / IDF features"]
    J --> F4["Model sims<br/>(bi-encoder cos, TF-IDF cos, BM25)"]
    C --> F5["Rank & competition features<br/>(computed over the whole candidate graph)"]
    J --> F6["Missingness & meta"]
    F1 & F2 & F3 & F4 & F5 & F6 --> O["feat.parquet (float32)"]
```

| Group | Features |
|---|---|
| **Name** (raw, core, translit, sorted tokens, nospace, each alias → max) | Jaro-Winkler, Levenshtein ratio, `token_set_ratio`, `token_sort_ratio`, `partial_ratio`, char-3gram Jaccard, Monge-Elkan (JW inner), exact core match, prefix match, token-count diff, domain-segmentation match, metaphone overlap |
| **Legal form** | equal / both present and different / one missing |
| **Address components** | house_no equal / conflict / missing; postcode equal / conflict / missing; street JW + token-set; city JW (catches typos like `MARCELULS`); state equal (after canonicalisation); unit/PMB equal / conflict; full-address token-set and TF-IDF cosine |
| **Rarity** | IDF-weighted name-token Jaccard; max IDF of shared tokens; count of shared rare tokens (IDF > τ); name-frequency count in S1 (how generic the name is) |
| **Model similarity** | bi-encoder cosine; TF-IDF cosine (name, address, joint); BM25 score |
| **Rank / competition** (both directions) | rank of cand within S1's list; **rank of this S1 within cand's list of competing S1s**; margin to the next-best S1 for this cand; number of S1s that retrieved this cand; `blocker_mask` bits |
| **Missingness / meta** | empty address flags, script of cand name, whether cand is S2 or S3, string lengths |

**Excluded on purpose:** raw `country`, and one-hot city or state identities, because they do not transfer to France.

**Implementation:**
- `rapidfuzz.process.cdist`-style batch calls, or `rapidfuzz` scorers in `multiprocessing` over polars chunks.
- Target throughput is about 1M pairs/s/node for the cheap features. Write output with float32 dtype.

---

## Stage 4: Stage-A Matcher (LightGBM)

```mermaid
flowchart LR
    F["feat.parquet + label"] --> K["GroupKFold k=5<br/>group = s1_id"]
    K --> L["LightGBM binary<br/>(num_leaves 255, lr 0.05,<br/>early stop on fold AUC-PR)"]
    L --> O["p_A (OOF on train)<br/>p_A (avg of 5 models on test)"]
    L --> I["Feature importance + SHAP<br/>→ Documentation"]
```

| Item | Choice |
|---|---|
| Model | [LightGBM](https://github.com/microsoft/LightGBM) (MIT). Alternative: [CatBoost](https://github.com/catboost/catboost) (Apache-2.0) |
| Objective | `binary`. Optionally try `lambdarank` grouped by S1 and compare end-to-end F0.5 |
| Training data | All candidates from Stage 2 on train, which gives realistic hard negatives. Downsample easy negatives (p < 0.001 in a quick first model) if memory is tight |
| Metric to watch | Pairwise AUC-PR plus **end-to-end macro F0.5** after Stage 8 |
| Output | `p_A` for every candidate pair |

---

## Stage 5: Stage-B Matcher (Cross-Encoder)

**Goal:** re-score only the uncertain pairs with a model that reads both records together.

```mermaid
flowchart LR
    A["pairs with 0.05 &lt; p_A &lt; 0.98<br/>(~10–20% of pairs)"] --> S["Ditto-style serialisation<br/>[COL] name [VAL] … [COL] addr [VAL] …<br/>‖ [COL] name [VAL] … [COL] addr [VAL] …"]
    S --> X["Fine-tuned multilingual cross-encoder<br/>BAAI/bge-reranker-v2-m3"]
    X --> O["p_B"]
```

| Item | Choice |
|---|---|
| Primary | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache-2.0, 568M, XLM-R backbone; covers Hindi, Kannada, French) |
| Faster | [`Alibaba-NLP/gte-multilingual-reranker-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base) (Apache-2.0, 306M) |
| Alternatives | [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (Apache-2.0), [`microsoft/mdeberta-v3-base`](https://huggingface.co/microsoft/mdeberta-v3-base) (MIT), [`FacebookAI/xlm-roberta-large`](https://huggingface.co/FacebookAI/xlm-roberta-large) (MIT) |
| Input | Both original **and** transliterated names, plus the parsed address. Put the S1 record first. max_len 128 |
| Training data | Stage-A OOF pairs in the uncertain band, plus some confident pairs for balance. BCE loss, 1–2 epochs, lr 2e-5, fp16/bf16, grouped folds |
| Augmentation | Ditto tricks: token drop, span shuffle, attribute swap. French-style synthetic noise (abbreviate `Rue`→`R.`, add `SARL`) to prepare for France |
| Inference | Batch 512, fp16, dynamic padding. Optionally export to ONNX/TensorRT |

---

## Stage 6: Collective / Stacking Matcher

**Goal:** use the structure of the whole candidate graph. This is where most of the precision gain comes from.

```mermaid
flowchart TD
    P["p_A, p_B for all pairs"] --> G["Build bipartite graph<br/>S1 ⟷ candidates (weighted by p)"]
    G --> C1["Owner features (cand side):<br/>is argmax S1 for this cand? · margin to 2nd S1 ·<br/>#S1 with p &gt; 0.5 for this cand"]
    G --> C2["Group features (S1 side):<br/>rank of p within S1 · Σp · #cands p&gt;0.5 ·<br/>gap to next candidate"]
    G --> C3["Consistency features:<br/>mean/max similarity of cand to other<br/>high-p cands of same S1 (S2⟷S3 agreement)"]
    C1 & C2 & C3 --> L["LightGBM-C (stacked, OOF)<br/>inputs: base feats + p_A + p_B + graph feats"]
    L --> O["p_C"]
```

**Why it helps:**
- Near-duplicate S1 businesses (for example two different `Summit Inc` records in the same city) compete for the same S2/S3 records. The "argmax owner" and "margin" features settle these contests.
- A candidate that agrees with the other confident candidates of the same S1 is probably correct.

---

## Stage 7: Optional LLM Judge

Use this only if time and GPU allow, and only for the hardest ~1% of pairs (0.35 < p_C < 0.65).

```mermaid
flowchart LR
    A["hardest ~1% pairs"] --> P["Prompt: two records →<br/>'Same business? yes/no'"]
    P --> M["Qwen3-8B + LoRA<br/>(fine-tuned classifier head or yes-token logit)"]
    M --> O["p_LLM → blended with p_C<br/>(weight tuned on OOF)"]
```

| Item | Choice |
|---|---|
| Primary | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (Apache-2.0, 8.2B) |
| Alternatives | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (Apache-2.0), [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) (MIT, 3.8B), [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) (Apache-2.0) |
| Fine-tuning | [PEFT](https://github.com/huggingface/peft) LoRA (r=16), 4-bit QLoRA via `bitsandbytes` if VRAM is short. Train on 100k–300k hard pairs |
| Inference | [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), reading the yes/no logit |

**Do not use** (license not MIT/Apache): Llama-family models, Gemma, Jellyfish EM models, jina-embeddings-v3 (CC-BY-NC).

**Check the parameter count.** Qwen3-8B has about 8.2B parameters including embeddings, which may exceed the "≤ 8B" limit. If it does, use Qwen2.5-7B-Instruct (7.6B) instead.

---

## Stage 8: Calibration, Assignment & F0.5 Decoding

```mermaid
flowchart TD
    P["final score per pair<br/>(p_C, or blend with p_LLM)"] --> CAL["Isotonic calibration<br/>(fit on OOF train)"]
    CAL --> OWN["One-owner assignment:<br/>for each S2/S3 cand keep only its argmax S1<br/>(ties → higher margin); drop the rest"]
    OWN --> DEC["Per-S1 expected-F0.5 decoding<br/>(includes empty set)"]
    DEC --> TUNE["Global offset δ + singleton-risk<br/>adjustment tuned on OOF macro-F0.5"]
    TUNE --> OUT["matching_results"]
```

### 8.1 Expected-F0.5 decoding

For one S1 with calibrated candidate probabilities `p₁ ≥ p₂ ≥ … ≥ p_K`:

```python
def decode(ps, beta2=0.25, delta=0.0):
    """Return k (number of top candidates to emit) maximising expected F_beta."""
    ps = sorted(ps, reverse=True)
    total = sum(ps)                           # expected number of true matches
    best_k = 0
    best = prod(1 - p for p in ps)            # E[F] of empty set = P(no true match)
    cum = 0.0
    for k, p in enumerate(ps, 1):
        cum += p
        ef = (1 + beta2) * cum / (beta2 * k + total)   # ratio approximation of E[F_beta]
        if ef > best + delta:
            best, best_k = ef, k
    return best_k
```

- The ratio approximation is fast. For the final submission, check it against a Monte-Carlo or exact dynamic-programming E[F] (Nan Ye et al., 2012) on a sample to confirm it doesn't cost points.
- Tune `delta` and an optional **minimum-probability floor** on OOF macro F0.5.
- Assignment must run **before** decoding, because it removes candidates that another S1 owns.

---

## Stage 9: Output, Validation & Packaging

```mermaid
flowchart LR
    A["decoded matches"] --> W1["matching_results.tsv<br/>one row per test S1, empty if none"]
    B["Stage-2 union"] --> W2["candidate_pairs.tsv"]
    W1 & W2 --> V["python3 utils/validate_submission.py<br/>--matching … --candidate … --test-dir dataset/test"]
    V -->|"PASS"| Z["<team>_submission.zip<br/>output/ · code/business_entity_resolution/ · Documentation_template.md"]
```

**Pre-submit assertions:**
- Row count = 1,732,544.
- No duplicate rows or IDs.
- Only S2/S3 IDs that exist in test.
- Matches ⊆ candidates.
- Every country present, **France included**.

---

## 15. Model Registry (Hugging Face)

| Stage | Role | Model (HF repo) | License | Params | Pick |
|---|---|---|---|---|---|
| 2c | Bi-encoder blocker | [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) | MIT | 278M | **Primary** |
| 2c | Bi-encoder blocker | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | MIT | 568M | Stronger |
| 2c | Bi-encoder blocker | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) | MIT | 118M | CPU / fast |
| 2c | Bi-encoder blocker | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Apache-2.0 | 0.6B | Alternative |
| 2c | Bi-encoder blocker | [`Alibaba-NLP/gte-multilingual-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) | Apache-2.0 | 305M | Alternative |
| 4 / 6 | Tabular matcher | [LightGBM](https://github.com/microsoft/LightGBM) | MIT | — | **Primary** |
| 4 / 6 | Tabular matcher | [CatBoost](https://github.com/catboost/catboost) | Apache-2.0 | — | Alternative |
| 5 | Cross-encoder | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache-2.0 | 568M | **Primary** |
| 5 | Cross-encoder | [`Alibaba-NLP/gte-multilingual-reranker-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base) | Apache-2.0 | 306M | Faster |
| 5 | Cross-encoder | [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Apache-2.0 | 0.6B | Alternative |
| 5 | Cross-encoder | [`microsoft/mdeberta-v3-base`](https://huggingface.co/microsoft/mdeberta-v3-base) | MIT | 278M | Alternative |
| 5 | Cross-encoder | [`FacebookAI/xlm-roberta-large`](https://huggingface.co/FacebookAI/xlm-roberta-large) | MIT | 560M | Alternative |
| 7 | LLM judge | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | Apache-2.0 | 8.2B* | Optional |
| 7 | LLM judge | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache-2.0 | 7.6B | Optional (safe on size) |
| 7 | LLM judge | [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) | MIT | 3.8B | Optional (cheap) |
| 7 | LLM judge | [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | Apache-2.0 | 7.2B | Optional |
| 1 | Transliteration | [AI4Bharat IndicXlit](https://github.com/AI4Bharat/IndicXlit) | MIT | 11M | Optional |

\* The count includes embeddings. Check it against the organisers' reading of "≤ 8B" before using this model.

> Before you freeze the registry, check each model card on Hugging Face for its **current** license and for newer Apache/MIT releases. These choices reflect knowledge up to mid-2026.

---

## 16. Libraries

| Purpose | Library | License |
|---|---|---|
| Dataframes / SQL | `polars`, `duckdb`, `pyarrow` | MIT / MIT / Apache-2.0 |
| String similarity | `rapidfuzz` | MIT |
| Phonetics | `jellyfish` (Python lib), `metaphone` | MIT / BSD |
| Transliteration | `anyascii`, `indic-transliteration` | ISC / MIT |
| Sparse top-k | `scikit-learn` TF-IDF + `sparse_dot_topn` | BSD / Apache-2.0 |
| ANN | `faiss-cpu` / `faiss-gpu` | MIT |
| Embeddings / cross-encoders | `sentence-transformers`, `transformers`, `torch` | Apache-2.0 / Apache-2.0 / BSD |
| GBDT | `lightgbm` (or `catboost`) | MIT (Apache-2.0) |
| Calibration | `scikit-learn` `IsotonicRegression` | BSD |
| LLM (optional) | `peft`, `bitsandbytes`, `vllm` | Apache-2.0 / MIT / Apache-2.0 |
| Config / tracking | `hydra-core` or `pydantic-settings`; `mlflow` (local) | MIT / Apache-2.0 |
| Baseline (optional) | `splink` (Fellegi–Sunter) | MIT |

Pin exact versions in `requirements.txt` and record the CUDA/torch build.

---

## 17. Validation Protocol

```mermaid
flowchart TD
    T["Train universe"] --> F["GroupKFold k=5 by S1<br/>(blocking over FULL S2/S3 pool →<br/>realistic negatives & competition)"]
    F --> M1["Blocking: pair completeness, RR, cands/S1"]
    F --> M2["Pairwise: AUC-PR, P/R at τ"]
    F --> M3["End-to-end macro F0.5<br/>(exact README formula, singletons incl.)"]
    T --> LOCO["Leave-one-country-out<br/>train US → eval India, train India → eval US<br/>(proxy for zero-shot France)"]
    M3 --> S["Slices: country · singleton vs non-singleton ·<br/>#matches bucket · non-Latin script · empty address"]
    LOCO --> S
```

- **Scorer:** write `src/eval/f05.py` to implement the README formula exactly (P, R per S1; a singleton scores 1 if the prediction is empty, else 0) and unit-test it on the README example (expected 0.714).
- **Gate:** a change is kept only if OOF macro F0.5 improves **and** the leave-one-country-out F0.5 does not drop.
- **Leaderboard use:** the public leaderboard is a subset of test. Choose final settings by OOF, not by public-leaderboard chasing.

---

## 18. Compute & Scale Budget

These are estimates. Re-measure after Stage 2.

| Stage | Work | CPU-only (32 cores, 128 GB) | With 1× 24–48 GB GPU |
|---|---|---|---|
| 1 Normalise | 26M records | ~20–40 min | same |
| 2b TF-IDF top-k | per country partition | ~1–2 h | same |
| 2c Embed + ANN | ~22M texts (train+test) | e5-small ~4–8 h | e5-base ~1–2 h; bge-m3 ~3–4 h |
| 3 Features | ~55M train + ~43M test pairs | ~2–4 h | same |
| 4 LightGBM | 5 folds × ~55M rows | ~2–4 h (downsampled negatives) | GPU LightGBM faster |
| 5 Cross-encoder | ~5–9M uncertain test pairs + training | not practical | ~4–10 h (fp16) |
| 7 LLM | ~0.4M pairs | — | ~3–6 h (vLLM) |

**Memory tips:**
- Process one country partition at a time.
- Use fp16 embeddings and float32 features.
- Store S2/S3 records with integer IDs (a mapping table) instead of strings.
- Write stage outputs as Parquet row groups of about 1M rows.

---

## 19. Code Layout

```
code/business_entity_resolution/
├── README.md                     # exact reproduce commands
├── requirements.txt              # pinned
├── configs/
│   └── default.yaml              # paths, k values, thresholds, model repos, seeds
└── src/
    ├── run_pipeline.py           # entry: --split train|test --stages 0-9
    ├── io/          load.py, write_outputs.py
    ├── normalize/   text.py, translit.py, legal_forms.py, address_parser.py,
    │                aliases.py, domains.py, dictionaries/ (abbrev, states, legal forms: hand-written)
    ├── blocking/    keys.py, tfidf_topk.py, biencoder_train.py, ann_faiss.py, union.py, metrics.py
    ├── features/    name_sims.py, addr_sims.py, rarity.py, model_sims.py, ranks.py, build.py
    ├── models/      lgbm_stage_a.py, cross_encoder.py, collective.py, llm_judge.py
    ├── decode/      calibrate.py, assign.py, expected_f.py
    ├── eval/        f05.py, cv.py, loco.py, report.py
    └── tests/       test_normalize.py, test_f05.py, test_outputs.py
```

**Run command** (documented in the README):

```bash
python -m src.run_pipeline --config configs/default.yaml --split train --stages 0-8   # fit + OOF
python -m src.run_pipeline --config configs/default.yaml --split test  --stages 0-9   # predict + write output/
python3 utils/validate_submission.py --matching output/matching_results.tsv \
        --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

---

## 20. Milestones

Each milestone produces a valid submission and an OOF report.

| # | Milestone | Contents | Exit criterion |
|---|---|---|---|
| M0 | Harness | Stage 0, F0.5 scorer, CV splitter, output writer + validator | Empty-prediction baseline scores ≈ 0.056 OOF (singleton share); validator PASS |
| M1 | Baseline | Stage 1 (basic), Stage 2b TF-IDF, rapidfuzz features, LightGBM-A, fixed threshold | First leaderboard score; blocking recall reported |
| M2 | Structure | One-owner assignment + expected-F0.5 decoding + isotonic calibration | OOF gain over M1 |
| M3 | Recall | Full normalisation (translit dictionary, address parser, aliases, domains) + fine-tuned bi-encoder blocker + address-only blocker | Pair completeness ≥ 0.995 |
| M4 | Precision | Cross-encoder on the uncertain band + collective LightGBM-C | OOF + leave-one-country-out gain |
| M5 | France hardening | French abbreviation and legal-form dictionaries, French-style augmentation, leave-one-country-out checks | No leave-one-country-out regression |
| M6 | Polish (optional) | LLM judge on the hardest ~1%, seed/fold ensembling | OOF gain > noise |
| M7 | Package | Clean `src/`, pinned requirements, README, filled `Documentation_template.md`, zip | Fresh-clone reproduce test passes |

---

## 21. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| France is zero-shot | Country-agnostic features; French dictionaries; synthetic French-style noise in cross-encoder training; multilingual backbones; leave-one-country-out gate |
| Blocking misses DBA / renamed businesses | Address-only blocker (2d); measure the recall of pairs with low name similarity separately |
| Generic names cause false merges | IDF/rarity features, one-owner assignment, competition-margin features |
| Singletons get false positives | Empty-set option in decoding; tune `delta` separately for S1s whose best candidate has a low margin |
| OOF leakage inflates CV | GroupKFold by S1 at every learned stage; the bi-encoder is trained without the evaluation fold |
| Scale / OOM | Per-country partitions, integer IDs, fp16, chunked Parquet, negative downsampling |
| License / size violations | Registry table above; verify every model card; keep LLM ≤ 7.6B if 8B counting is ambiguous |
| Candidate-file mismatch | Stage 4 reads only from the `candidate_pairs` artefact, and an assertion checks matches ⊆ candidates |

---

## 22. Fair-Play Compliance

- **No** geocoding APIs, business registries, commercial ER services, or web lookups at any stage.
- Hand-written dictionaries (street-suffix abbreviations, legal forms, state code ↔ name ↔ native script) are general linguistic knowledge. They are **not** entity lookups. List them in the documentation.
- Transliteration tables are **mined from the training pairs** wherever possible.
- Pretrained open models are used only as general-purpose encoders or classifiers, all MIT/Apache-2.0 and ≤ 8B.
- `libpostal`, if used, runs fully offline. Note it in the documentation.

---

## 23. References

**Surveys & blocking**
- Papadakis, Skoutas, Thanos, Palpanas. *Blocking and Filtering Techniques for Entity Resolution: A Survey.* ACM CSUR 2020.
- Paulsen, Govind, Doan. *Sparkly: A Simple yet Surprisingly Strong TF/IDF Blocker for Entity Matching.* VLDB 2023.
- Thirumuruganathan et al. *Deep Learning for Blocking in Entity Matching: A Design Space Exploration (DeepBlocker).* VLDB 2021.

**Matching**
- Fellegi & Sunter. *A Theory for Record Linkage.* JASA 1969.
- Mudgal et al. *Deep Learning for Entity Matching: A Design Space Exploration (DeepMatcher).* SIGMOD 2018.
- Li et al. *Deep Entity Matching with Pre-Trained Language Models (Ditto).* VLDB 2021. Code: [megagonlabs/ditto](https://github.com/megagonlabs/ditto)
- Wang et al. *Sudowoodo: Contrastive Self-supervised Learning for Multi-purpose Data Integration.* ICDE 2023.
- Tu et al. *Unicorn: A Unified Multi-tasking Model for Supporting Matching Tasks in Data Integration.* SIGMOD 2023.
- Peeters, Steiner, Bizer. *Entity Matching using Large Language Models.* EDBT 2025.
- Zhang et al. *AnyMatch: Efficient Zero-Shot Entity Matching with a Small Language Model.* 2024.

**Decoding for F-measure**
- Jansche. *A Maximum Expected Utility Framework for Binary Sequence Labeling.* ACL 2007.
- Nan Ye, Chai, Lee, Chieu. *Optimizing F-measures: A Tale of Two Approaches.* ICML 2012.

**Embeddings / rerankers**
- Wang et al. *Multilingual E5 Text Embeddings.* 2024.
- Chen et al. *BGE M3-Embedding.* 2024.
- Reimers & Gurevych. *Sentence-BERT.* EMNLP 2019.

**Toolkits**
- [Splink](https://github.com/moj-analytical-services/splink)
- [pyJedAI](https://github.com/AI-team-UoA/pyJedAI)
- [recordlinkage](https://github.com/J535D165/recordlinkage)
- [dedupe](https://github.com/dedupeio/dedupe)
- [Zingg](https://github.com/zinggAI/zingg)
- [libpostal](https://github.com/openvenues/libpostal)
