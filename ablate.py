# history_selection_retrieval_ablation.py

import os
import re
import json
import time
import random
import hashlib
import sqlite3
import zipfile
import threading
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIG
# ============================================================

SEED = 42

N_MULTI = 100
N_SINGLE = 100

MAX_WORKERS = 100

# IMPORTANT:
# 100 Python workers are allowed,
# but only this many simultaneous OpenRouter calls.
MAX_LLM_CONCURRENCY = 10

TOP_K = 5

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

LLM_MODEL = "qwen/qwen3-8b"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

REQUEST_TIMEOUT = 120
MAX_RETRIES = 8

CACHE_PATH = "history_ablation_cache_qwen.sqlite"

DATA_DIR = Path("./data")
RESULT_DIR = Path("./results")

MULTIDOC2DIAL_URL = (
    "https://doc2dial.github.io/"
    "multidoc2dial/file/multidoc2dial.zip"
)

STRATEGIES = [
    "current",
    "rewrite",
    "select",
    "select_rewrite",
]


random.seed(SEED)
np.random.seed(SEED)

DATA_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# ============================================================
# GLOBAL SEMAPHORE
# ============================================================

LLM_SEMAPHORE = threading.Semaphore(
    MAX_LLM_CONCURRENCY
)

thread_local = threading.local()


# ============================================================
# SQLITE CACHE
# ============================================================

class SQLiteCache:

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

        conn = sqlite3.connect(self.path)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            cache_key TEXT PRIMARY KEY,
            stage TEXT,
            value TEXT,
            created_at REAL
        )
        """)

        conn.commit()
        conn.close()

    def get(self, key):

        conn = sqlite3.connect(self.path)

        try:

            row = conn.execute(
                """
                SELECT value
                FROM cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()

            if row is None:
                return None

            return json.loads(
                row[0]
            )

        finally:
            conn.close()

    def set(
        self,
        key,
        stage,
        value,
    ):

        serialized = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
        )

        with self.lock:

            conn = sqlite3.connect(
                self.path
            )

            try:

                conn.execute(
                    """
                    INSERT OR REPLACE INTO cache
                    (
                        cache_key,
                        stage,
                        value,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        key,
                        stage,
                        serialized,
                        time.time(),
                    ),
                )

                conn.commit()

            finally:
                conn.close()

    def count(self):

        conn = sqlite3.connect(
            self.path
        )

        try:

            return conn.execute(
                """
                SELECT COUNT(*)
                FROM cache
                """
            ).fetchone()[0]

        finally:
            conn.close()


CACHE = SQLiteCache(
    CACHE_PATH
)


def make_cache_key(
    stage,
    payload,
):

    raw = json.dumps(
        {
            "stage": stage,
            "payload": payload,
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


# ============================================================
# REQUEST SESSION
# ============================================================

def get_session():

    if not hasattr(
        thread_local,
        "session",
    ):

        thread_local.session = (
            requests.Session()
        )

    return thread_local.session


# ============================================================
# OPENROUTER
# ============================================================

def openrouter_chat(
    stage,
    messages,
    max_tokens=256,
):

    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }

    key = make_cache_key(
        stage,
        payload,
    )

    # ----------------------------------------
    # CACHE HIT
    # ----------------------------------------

    cached = CACHE.get(key)

    if cached is not None:

        return (
            cached["text"],
            True,
        )

    if not OPENROUTER_API_KEY:

        raise RuntimeError(
            "OPENROUTER_API_KEY is not set"
        )

    headers = {
        "Authorization":
            f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type":
            "application/json",
    }

    last_error = None

    for attempt in range(
        MAX_RETRIES
    ):

        try:

            # ----------------------------------------
            # Limit actual external concurrency
            # ----------------------------------------

            with LLM_SEMAPHORE:

                r = get_session().post(
                    OPENROUTER_URL,
                    headers=headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

            # ----------------------------------------
            # TRANSIENT ERROR
            # ----------------------------------------

            if r.status_code in {
                408,
                409,
                429,
                500,
                502,
                503,
                504,
            }:

                retry_after = (
                    r.headers.get(
                        "Retry-After"
                    )
                )

                delay = None

                if retry_after:

                    try:
                        delay = float(
                            retry_after
                        )
                    except Exception:
                        pass

                if delay is None:

                    delay = min(
                        2 ** attempt
                        + random.uniform(
                            0,
                            1.5,
                        ),
                        30,
                    )

                last_error = (
                    RuntimeError(
                        f"HTTP "
                        f"{r.status_code}: "
                        f"{r.text[:500]}"
                    )
                )

                time.sleep(delay)

                continue

            # ----------------------------------------
            # HARD HTTP ERROR
            # ----------------------------------------

            r.raise_for_status()

            data = r.json()

            choices = data.get(
                "choices",
                [],
            )

            if not choices:

                raise RuntimeError(
                    f"No choices: {data}"
                )

            message = choices[0].get(
                "message",
                {},
            )

            text = message.get(
                "content"
            )

            if text is None:

                raise RuntimeError(
                    f"No message content: "
                    f"{data}"
                )

            text = text.strip()

            if not text:

                raise RuntimeError(
                    "Blank model response"
                )

            # ----------------------------------------
            # CACHE SUCCESS ONLY
            # ----------------------------------------

            CACHE.set(
                key,
                stage,
                {
                    "text": text,
                },
            )

            return (
                text,
                False,
            )

        except Exception as e:

            last_error = e

            if attempt >= (
                MAX_RETRIES - 1
            ):
                break

            delay = min(
                2 ** attempt
                + random.uniform(
                    0,
                    1.5,
                ),
                30,
            )

            time.sleep(delay)

    # ----------------------------------------
    # IMPORTANT:
    # ERRORS ARE NEVER CACHED
    # ----------------------------------------

    raise RuntimeError(
        f"OpenRouter failed after "
        f"{MAX_RETRIES} attempts: "
        f"{last_error}"
    )


# ============================================================
# HISTORY UTILS
# ============================================================

def history_to_text(
    history,
):

    lines = []

    for i, turn in enumerate(
        history
    ):

        role = turn.get(
            "role",
            "unknown",
        )

        text = turn.get(
            "text",
            "",
        )

        lines.append(
            f"[{i}] {role}: {text}"
        )

    return "\n".join(
        lines
    )


# ============================================================
# HISTORY SELECTOR
# ============================================================

def select_history(
    history,
    query,
):

    if not history:
        return []

    formatted = history_to_text(
        history
    )

    messages = [
        {
            "role": "system",
            "content": """
You are a conversation-history selector.

Given previous dialogue turns and the current user query,
select only the previous turns needed to correctly understand
the current query for document retrieval.

Select turns containing relevant:
- entities
- constraints
- references
- previous questions
- previous answers
- temporal information

Do not select irrelevant history.

Return ONLY valid JSON in this exact format:

{"indices": [0, 2, 5]}

If no previous turn is needed:

{"indices": []}
""".strip(),
        },
        {
            "role": "user",
            "content": f"""
Conversation history:

{formatted}

Current query:

{query}
""".strip(),
        },
    ]

    text, _ = openrouter_chat(
        stage="history_select_v3",
        messages=messages,
        max_tokens=100,
    )

    # ----------------------------------------
    # Robust parse
    # ----------------------------------------

    try:

        cleaned = (
            text
            .replace(
                "```json",
                "",
            )
            .replace(
                "```",
                "",
            )
            .strip()
        )

        match = re.search(
            r"\{[\s\S]*\}",
            cleaned,
        )

        if not match:

            # Formatting failure:
            # do NOT fail entire sample
            return []

        obj = json.loads(
            match.group(0)
        )

        indices = obj.get(
            "indices",
            [],
        )

        selected = []
        seen = set()

        for idx in indices:

            if not isinstance(
                idx,
                int,
            ):
                continue

            if idx in seen:
                continue

            if (
                0 <= idx
                < len(history)
            ):

                selected.append(
                    history[idx]
                )

                seen.add(idx)

        return selected

    except Exception:

        # Do not drop the sample
        return []


# ============================================================
# QUERY REWRITE
# ============================================================

def rewrite_query(
    history,
    query,
):

    history_text = (
        history_to_text(
            history
        )
    )

    messages = [
        {
            "role": "system",
            "content": """
Rewrite the current user query as a concise standalone
search query for document retrieval.

Use conversation history only when necessary.

Resolve:
- pronouns
- references
- omitted entities
- previous topic references
- temporal/contextual dependencies

Preserve important names, entities, constraints, and dates.

Do NOT answer the question.
Do NOT add unsupported facts.

Return ONLY the rewritten search query.
""".strip(),
        },
        {
            "role": "user",
            "content": f"""
Conversation history:

{history_text if history_text else "(none)"}

Current query:

{query}
""".strip(),
        },
    ]

    text, _ = openrouter_chat(
        stage="query_rewrite_v3",
        messages=messages,
        max_tokens=128,
    )

    return text.strip()


# ============================================================
# MULTIDOC2DIAL DOWNLOAD
# ============================================================

def download_multidoc2dial():

    zip_path = (
        DATA_DIR
        / "multidoc2dial.zip"
    )

    extract_dir = (
        DATA_DIR
        / "multidoc2dial_extracted"
    )

    expected = (
        extract_dir
        / "multidoc2dial"
        / "multidoc2dial_doc.json"
    )

    if expected.exists():

        return extract_dir

    print(
        "Downloading MultiDoc2Dial..."
    )

    if not zip_path.exists():

        with requests.get(
            MULTIDOC2DIAL_URL,
            stream=True,
            timeout=120,
        ) as r:

            r.raise_for_status()

            with open(
                zip_path,
                "wb",
            ) as f:

                for chunk in (
                    r.iter_content(
                        1024 * 1024
                    )
                ):

                    if chunk:

                        f.write(
                            chunk
                        )

    extract_dir.mkdir(
        exist_ok=True
    )

    with zipfile.ZipFile(
        zip_path
    ) as z:

        z.extractall(
            extract_dir
        )

    return extract_dir


# ============================================================
# LOAD MULTIDOC2DIAL
# ============================================================

def load_multidoc2dial(
    n_samples=100,
):

    root = (
        download_multidoc2dial()
    )

    base = (
        root
        / "multidoc2dial"
    )

    doc_path = (
        base
        / "multidoc2dial_doc.json"
    )

    dial_path = (
        base
        / (
            "multidoc2dial_"
            "dial_validation.json"
        )
    )

    with open(
        doc_path,
        "r",
        encoding="utf-8",
    ) as f:

        raw_docs = (
            json.load(f)[
                "doc_data"
            ]
        )

    documents = []
    known_doc_ids = set()

    for (
        domain,
        domain_docs
    ) in raw_docs.items():

        for (
            doc_id,
            doc
        ) in domain_docs.items():

            text = doc.get(
                "doc_text",
                "",
            )

            title = doc.get(
                "title",
                "",
            )

            documents.append({
                "id": doc_id,
                "domain": domain,
                "title": title,
                "text": text,
            })

            known_doc_ids.add(
                doc_id
            )

    with open(
        dial_path,
        "r",
        encoding="utf-8",
    ) as f:

        dial_data = (
            json.load(f)[
                "dial_data"
            ]
        )

    candidates = []

    for (
        domain,
        dialogues
    ) in dial_data.items():

        for dialogue in dialogues:

            dial_id = dialogue[
                "dial_id"
            ]

            turns = dialogue[
                "turns"
            ]

            history = []

            for turn in turns:

                role = turn[
                    "role"
                ]

                utterance = (
                    turn[
                        "utterance"
                    ]
                    .replace(
                        "\n",
                        " ",
                    )
                    .strip()
                )

                # ------------------------------------
                # Evaluate user turns only
                # ------------------------------------

                if role == "user":

                    refs = turn.get(
                        "references",
                        [],
                    )

                    gold_doc_ids = sorted(
                        {
                            ref["doc_id"]
                            for ref in refs
                            if (
                                ref.get(
                                    "doc_id"
                                )
                                in known_doc_ids
                            )
                        }
                    )

                    if (
                        gold_doc_ids
                        and len(history) > 0
                    ):

                        candidates.append({
                            "id": (
                                f"{dial_id}_"
                                f"{turn['turn_id']}"
                            ),
                            "dataset":
                                "multidoc2dial",
                            "query":
                                utterance,
                            "history":
                                list(history),
                            "gold_doc_ids":
                                gold_doc_ids,
                        })

                history.append({
                    "role": role,
                    "text": utterance,
                })

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        candidates
    )

    selected = (
        candidates[
            :n_samples
        ]
    )

    print(
        f"MultiDoc2Dial: "
        f"{len(selected)} queries "
        f"/ {len(documents)} docs"
    )

    return (
        selected,
        documents,
    )


# ============================================================
# LOAD SQUAD
# ============================================================

def load_squad(
    n_samples=100,
):

    ds = load_dataset(
        "rajpurkar/squad",
        split="validation",
    )

    indices = list(
        range(
            len(ds)
        )
    )

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        indices
    )

    samples = []
    documents = []

    context_to_id = {}

    # ----------------------------------------
    # Select evaluated QA samples
    # ----------------------------------------

    for idx in indices:

        row = ds[idx]

        context = row[
            "context"
        ]

        if (
            context
            not in context_to_id
        ):

            doc_id = (
                f"squad_doc_"
                f"{len(context_to_id)}"
            )

            context_to_id[
                context
            ] = doc_id

            documents.append({
                "id": doc_id,
                "title": row.get(
                    "title",
                    "",
                ),
                "text": context,
            })

        doc_id = (
            context_to_id[
                context
            ]
        )

        samples.append({
            "id": (
                f"squad_"
                f"{row['id']}"
            ),
            "dataset": "squad",
            "query": row[
                "question"
            ],
            "history": [],
            "gold_doc_ids": [
                doc_id
            ],
        })

        if len(samples) >= (
            n_samples
        ):
            break

    # ----------------------------------------
    # Add distractor documents
    # ----------------------------------------

    target_docs = max(
        500,
        n_samples * 5,
    )

    for idx in indices:

        row = ds[idx]

        context = row[
            "context"
        ]

        if (
            context
            in context_to_id
        ):
            continue

        doc_id = (
            f"squad_doc_"
            f"{len(context_to_id)}"
        )

        context_to_id[
            context
        ] = doc_id

        documents.append({
            "id": doc_id,
            "title": row.get(
                "title",
                "",
            ),
            "text": context,
        })

        if (
            len(documents)
            >= target_docs
        ):
            break

    print(
        f"SQuAD: "
        f"{len(samples)} queries "
        f"/ {len(documents)} docs"
    )

    return (
        samples,
        documents,
    )


# ============================================================
# DENSE RETRIEVER
# ============================================================

class DenseRetriever:

    def __init__(
        self,
        documents,
        model_name,
    ):

        self.documents = (
            documents
        )

        print(
            f"Loading embedder: "
            f"{model_name}"
        )

        self.model = (
            SentenceTransformer(
                model_name
            )
        )

        corpus_texts = []

        for doc in documents:

            title = doc.get(
                "title",
                "",
            )

            text = doc.get(
                "text",
                "",
            )

            if title:

                full_text = (
                    title
                    + "\n"
                    + text
                )

            else:

                full_text = text

            corpus_texts.append(
                full_text
            )

        print(
            f"Embedding "
            f"{len(corpus_texts)} "
            f"documents..."
        )

        embeddings = (
            self.model.encode(
                corpus_texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
        )

        self.embeddings = (
            np.asarray(
                embeddings,
                dtype=np.float32,
            )
        )

    def retrieve_batch(
        self,
        queries,
        top_k=5,
    ):

        if not queries:
            return []

        q_embeddings = (
            self.model.encode(
                queries,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )

        q_embeddings = (
            np.asarray(
                q_embeddings,
                dtype=np.float32,
            )
        )

        scores = (
            q_embeddings
            @ self.embeddings.T
        )

        k = min(
            top_k,
            scores.shape[1],
        )

        top_indices = (
            np.argpartition(
                -scores,
                kth=k - 1,
                axis=1,
            )[:, :k]
        )

        outputs = []

        for row_idx in range(
            len(queries)
        ):

            idxs = (
                top_indices[
                    row_idx
                ]
            )

            idxs = sorted(
                idxs,
                key=lambda i:
                    -scores[
                        row_idx,
                        i
                    ],
            )

            ranking = []

            for i in idxs:

                ranking.append({
                    "id":
                        self.documents[
                            i
                        ]["id"],
                    "score":
                        float(
                            scores[
                                row_idx,
                                i
                            ]
                        ),
                })

            outputs.append(
                ranking
            )

        return outputs


# ============================================================
# BUILD QUERY BY STRATEGY
# ============================================================

def build_query(
    sample,
    strategy,
):

    history = sample[
        "history"
    ]

    query = sample[
        "query"
    ]

    # ----------------------------------------
    # CURRENT ONLY
    # ----------------------------------------

    if strategy == "current":

        return {
            "retrieval_query":
                query,
            "selected_history":
                [],
        }

    # ----------------------------------------
    # FULL HISTORY -> REWRITE
    # ----------------------------------------

    if strategy == "rewrite":

        rewritten = (
            rewrite_query(
                history,
                query,
            )
        )

        return {
            "retrieval_query":
                rewritten,
            "selected_history":
                history,
        }

    # ----------------------------------------
    # SELECT HISTORY -> CONCAT -> RETRIEVE
    # ----------------------------------------

    if strategy == "select":

        selected = (
            select_history(
                history,
                query,
            )
        )

        if selected:

            selected_text = (
                history_to_text(
                    selected
                )
            )

            retrieval_query = (
                selected_text
                + "\nCurrent query: "
                + query
            )

        else:

            retrieval_query = (
                query
            )

        return {
            "retrieval_query":
                retrieval_query,
            "selected_history":
                selected,
        }

    # ----------------------------------------
    # SELECT -> REWRITE
    # ----------------------------------------

    if strategy == (
        "select_rewrite"
    ):

        selected = (
            select_history(
                history,
                query,
            )
        )

        rewritten = (
            rewrite_query(
                selected,
                query,
            )
        )

        return {
            "retrieval_query":
                rewritten,
            "selected_history":
                selected,
        }

    raise ValueError(
        f"Unknown strategy: "
        f"{strategy}"
    )


# ============================================================
# TRANSFORM ONE
# ============================================================

def transform_one(
    sample,
    strategy,
):

    start = time.time()

    try:

        result = build_query(
            sample,
            strategy,
        )

        return {
            "id":
                sample["id"],
            "dataset":
                sample[
                    "dataset"
                ],
            "strategy":
                strategy,
            "status":
                "ok",
            "query":
                sample[
                    "query"
                ],
            "retrieval_query":
                result[
                    "retrieval_query"
                ],
            "history_turns":
                len(
                    sample[
                        "history"
                    ]
                ),
            "selected_turns":
                len(
                    result[
                        "selected_history"
                    ]
                ),
            "gold_doc_ids":
                sample[
                    "gold_doc_ids"
                ],
            "transform_latency":
                (
                    time.time()
                    - start
                ),
        }

    except Exception as e:

        return {
            "id":
                sample["id"],
            "dataset":
                sample[
                    "dataset"
                ],
            "strategy":
                strategy,
            "status":
                "error",
            "error":
                repr(e),
            "history_turns":
                len(
                    sample[
                        "history"
                    ]
                ),
            "transform_latency":
                (
                    time.time()
                    - start
                ),
        }


# ============================================================
# PARALLEL TRANSFORM
# ============================================================

def parallel_transform(
    samples,
    strategy,
):

    # current requires no LLM
    if strategy == "current":

        return [
            transform_one(
                sample,
                strategy,
            )
            for sample in samples
        ]

    # Also:
    # if SQuAD + select,
    # history is empty and selector immediately returns []
    # so this will finish instantly.

    results = []

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = [
            executor.submit(
                transform_one,
                sample,
                strategy,
            )
            for sample in samples
        ]

        for future in tqdm(
            as_completed(
                futures
            ),
            total=len(futures),
            desc=f"{strategy} LLM",
        ):

            try:

                results.append(
                    future.result()
                )

            except Exception as e:

                # This should rarely happen because
                # transform_one already catches exceptions.
                results.append({
                    "id": "unknown",
                    "dataset": "unknown",
                    "strategy":
                        strategy,
                    "status":
                        "error",
                    "error":
                        repr(e),
                })

    order = {
        sample["id"]: i
        for i, sample
        in enumerate(samples)
    }

    results.sort(
        key=lambda x:
            order.get(
                x.get("id"),
                999999,
            )
    )

    return results


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def score_retrieval(
    ranked_docs,
    gold_ids,
):

    gold_ids = set(
        gold_ids
    )

    ranked_ids = [
        x["id"]
        for x in ranked_docs
    ]

    recall1 = float(
        any(
            doc_id
            in gold_ids
            for doc_id
            in ranked_ids[:1]
        )
    )

    recall5 = float(
        any(
            doc_id
            in gold_ids
            for doc_id
            in ranked_ids[:5]
        )
    )

    rr = 0.0

    for rank, doc_id in enumerate(
        ranked_ids,
        start=1,
    ):

        if doc_id in gold_ids:

            rr = (
                1.0
                / rank
            )

            break

    return (
        recall1,
        recall5,
        rr,
    )


# ============================================================
# EVALUATE STRATEGY
# ============================================================

def evaluate_strategy(
    dataset_name,
    samples,
    retriever,
    strategy,
):

    print()
    print(
        "=" * 110
    )

    print(
        f"{dataset_name}"
        f" | {strategy}"
        f" | n={len(samples)}"
        f" | workers={MAX_WORKERS}"
        f" | llm_concurrency="
        f"{MAX_LLM_CONCURRENCY}"
    )

    print(
        "=" * 110
    )

    wall_start = (
        time.time()
    )

    transformed = (
        parallel_transform(
            samples,
            strategy,
        )
    )

    valid = [
        row
        for row
        in transformed
        if (
            row.get(
                "status"
            )
            == "ok"
        )
    ]

    errors = [
        row
        for row
        in transformed
        if (
            row.get(
                "status"
            )
            == "error"
        )
    ]

    # ----------------------------------------
    # Retrieval only for valid transformations
    # ----------------------------------------

    if valid:

        queries = [
            row[
                "retrieval_query"
            ]
            for row in valid
        ]

        retrieval_start = (
            time.time()
        )

        rankings = (
            retriever.retrieve_batch(
                queries,
                top_k=TOP_K,
            )
        )

        retrieval_elapsed = (
            time.time()
            - retrieval_start
        )

        per_query_retrieval_latency = (
            retrieval_elapsed
            / len(valid)
        )

        for (
            row,
            ranking
        ) in zip(
            valid,
            rankings,
        ):

            (
                recall1,
                recall5,
                mrr
            ) = score_retrieval(
                ranking,
                row[
                    "gold_doc_ids"
                ],
            )

            row[
                "retrieved_ids"
            ] = [
                x["id"]
                for x
                in ranking
            ]

            row[
                "recall@1"
            ] = recall1

            row[
                "recall@5"
            ] = recall5

            row[
                "mrr"
            ] = mrr

            row[
                "retrieval_latency"
            ] = (
                per_query_retrieval_latency
            )

            row[
                "total_latency"
            ] = (
                row[
                    "transform_latency"
                ]
                + per_query_retrieval_latency
            )

    # ----------------------------------------
    # Save per-example output
    # ----------------------------------------

    output_path = (
        RESULT_DIR
        / (
            f"{dataset_name}_"
            f"{strategy}.jsonl"
        )
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        for row in transformed:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    wall = (
        time.time()
        - wall_start
    )

    n_total = len(
        transformed
    )

    n_valid = len(
        valid
    )

    n_errors = len(
        errors
    )

    success_rate = (
        n_valid / n_total
        if n_total
        else 0.0
    )

    # ----------------------------------------
    # Valid-only metrics
    # ----------------------------------------

    if valid:

        valid_r1 = float(
            np.mean([
                x["recall@1"]
                for x
                in valid
            ])
        )

        valid_r5 = float(
            np.mean([
                x["recall@5"]
                for x
                in valid
            ])
        )

        valid_mrr = float(
            np.mean([
                x["mrr"]
                for x
                in valid
            ])
        )

        avg_history = float(
            np.mean([
                x[
                    "history_turns"
                ]
                for x
                in valid
            ])
        )

        avg_selected = float(
            np.mean([
                x[
                    "selected_turns"
                ]
                for x
                in valid
            ])
        )

        avg_latency = float(
            np.mean([
                x[
                    "total_latency"
                ]
                for x
                in valid
            ])
        )

    else:

        valid_r1 = 0.0
        valid_r5 = 0.0
        valid_mrr = 0.0

        avg_history = 0.0
        avg_selected = 0.0
        avg_latency = float(
            "nan"
        )

    # ----------------------------------------
    # Effective metrics
    #
    # failed pipeline call = retrieval failure
    #
    # This prevents:
    #   3 successful queries -> R@5=1.0
    # from looking amazing.
    # ----------------------------------------

    effective_r1 = (
        valid_r1
        * success_rate
    )

    effective_r5 = (
        valid_r5
        * success_rate
    )

    effective_mrr = (
        valid_mrr
        * success_rate
    )

    return {
        "dataset":
            dataset_name,
        "strategy":
            strategy,
        "total":
            n_total,
        "valid":
            n_valid,
        "errors":
            n_errors,
        "success_rate":
            success_rate,

        "valid_recall@1":
            valid_r1,
        "valid_recall@5":
            valid_r5,
        "valid_mrr":
            valid_mrr,

        "effective_recall@1":
            effective_r1,
        "effective_recall@5":
            effective_r5,
        "effective_mrr":
            effective_mrr,

        "avg_history":
            avg_history,
        "avg_selected":
            avg_selected,

        "latency":
            avg_latency,
        "wall":
            wall,
    }


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    summaries,
):

    print()
    print(
        "=" * 185
    )

    print(
        "MULTI-TURN vs SINGLE-TURN "
        "HISTORY SELECTION / QUERY REWRITE "
        "RETRIEVAL ABLATION"
    )

    print(
        "=" * 185
    )

    header = (
        f"{'Dataset':<18}"
        f"{'Strategy':<18}"
        f"{'Valid':>8}"
        f"{'Err':>7}"
        f"{'Succ':>9}"
        f"{'vR@1':>10}"
        f"{'vR@5':>10}"
        f"{'vMRR':>10}"
        f"{'eR@1':>10}"
        f"{'eR@5':>10}"
        f"{'eMRR':>10}"
        f"{'Hist':>9}"
        f"{'Sel':>9}"
        f"{'Latency':>11}"
        f"{'Wall':>11}"
    )

    print(
        header
    )

    print(
        "-" * len(header)
    )

    for x in summaries:

        print(
            f"{x['dataset']:<18}"
            f"{x['strategy']:<18}"
            f"{x['valid']:>8}"
            f"{x['errors']:>7}"
            f"{x['success_rate']:>9.3f}"
            f"{x['valid_recall@1']:>10.4f}"
            f"{x['valid_recall@5']:>10.4f}"
            f"{x['valid_mrr']:>10.4f}"
            f"{x['effective_recall@1']:>10.4f}"
            f"{x['effective_recall@5']:>10.4f}"
            f"{x['effective_mrr']:>10.4f}"
            f"{x['avg_history']:>9.2f}"
            f"{x['avg_selected']:>9.2f}"
            f"{x['latency']:>11.3f}"
            f"{x['wall']:>11.3f}"
        )

    print(
        "=" * 185
    )

    print()
    print(
        "vR@K/vMRR = valid requests only"
    )

    print(
        "eR@K/eMRR = effective metric "
        "(failed pipeline request counts as failure)"
    )


# ============================================================
# ERROR SUMMARY
# ============================================================

def print_error_examples(
    dataset_name,
    strategy,
    max_examples=3,
):

    path = (
        RESULT_DIR
        / (
            f"{dataset_name}_"
            f"{strategy}.jsonl"
        )
    )

    if not path.exists():
        return

    examples = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            row = json.loads(
                line
            )

            if (
                row.get(
                    "status"
                )
                == "error"
            ):

                examples.append(
                    row.get(
                        "error",
                        "",
                    )
                )

                if len(examples) >= (
                    max_examples
                ):
                    break

    if examples:

        print()
        print(
            f"[Errors] "
            f"{dataset_name} / "
            f"{strategy}"
        )

        for i, error in enumerate(
            examples,
            start=1,
        ):

            print(
                f"  {i}. {error}"
            )


# ============================================================
# MAIN
# ============================================================
def main():

    global MAX_WORKERS
    global MAX_LLM_CONCURRENCY
    global LLM_SEMAPHORE

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--multi",
        type=int,
        default=N_MULTI,
    )

    parser.add_argument(
        "--single",
        type=int,
        default=N_SINGLE,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
    )

    parser.add_argument(
        "--llm-concurrency",
        type=int,
        default=MAX_LLM_CONCURRENCY,
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=STRATEGIES,
        choices=STRATEGIES,
    )

    args = parser.parse_args()

    MAX_WORKERS = args.workers
    MAX_LLM_CONCURRENCY = args.llm_concurrency

    LLM_SEMAPHORE = threading.Semaphore(
        MAX_LLM_CONCURRENCY
    )

    print(
        f"Existing cache entries: "
        f"{CACHE.count()}"
    )

    print(
        f"Python workers: "
        f"{MAX_WORKERS}"
    )

    print(
        f"OpenRouter concurrency: "
        f"{MAX_LLM_CONCURRENCY}"
    )

    (
        multi_samples,
        multi_docs,
    ) = load_multidoc2dial(
        n_samples=args.multi,
    )

    multi_retriever = DenseRetriever(
        multi_docs,
        EMBED_MODEL,
    )

    (
        single_samples,
        single_docs,
    ) = load_squad(
        n_samples=args.single,
    )

    single_retriever = DenseRetriever(
        single_docs,
        EMBED_MODEL,
    )

    summaries = []

    for strategy in args.strategies:

        summary = evaluate_strategy(
            "multidoc2dial",
            multi_samples,
            multi_retriever,
            strategy,
        )

        summaries.append(summary)

        print(
            f"\n[MULTI / {strategy}] "
            f"success={summary['success_rate']:.3f} "
            f"valid_R@5={summary['valid_recall@5']:.4f} "
            f"effective_R@5={summary['effective_recall@5']:.4f} "
            f"MRR={summary['valid_mrr']:.4f}"
        )

        print_error_examples(
            "multidoc2dial",
            strategy,
        )

    for strategy in args.strategies:

        summary = evaluate_strategy(
            "squad",
            single_samples,
            single_retriever,
            strategy,
        )

        summaries.append(summary)

        print(
            f"\n[SINGLE / {strategy}] "
            f"success={summary['success_rate']:.3f} "
            f"valid_R@5={summary['valid_recall@5']:.4f} "
            f"effective_R@5={summary['effective_recall@5']:.4f} "
            f"MRR={summary['valid_mrr']:.4f}"
        )

        print_error_examples(
            "squad",
            strategy,
        )

    print_summary(summaries)

    summary_path = (
        RESULT_DIR
        / "summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summaries,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\nSaved summary to: "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()
