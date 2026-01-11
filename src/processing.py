import pandas as pd
import numpy as np
import os
import re
from typing import List, Dict, Any
from transformers import pipeline
import pickle
from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer

# Global variable for NLI pipeline; initialized at module load
nli_pipeline = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)

# Global variable for embedding model; lazy initialized
_embedding_model = None

def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model

# Cache for embeddings in the session
_embedding_cache = {}

# Cache for evidence retrieval (keyed by original claim text)
_evidence_cache = {}
# Mapping from sub-claims to original claims
_subclaim_to_original = {}

# Pathway table for storing chunks and embeddings
# Table structure: {chunks_id: {"chunk_text": str, "embedding": np.ndarray}}
_pathway_chunks_table = None
_pathway_table_chunks_list = None
_pathway_table_embeddings_array = None

def load_hypotheses(csv_path: str) -> pd.DataFrame:
    """
    Load test(1).csv or train(3).csv containing hypothetical backstories.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    return df


def extract_claims_from_df(df: pd.DataFrame) -> List[Dict]:
    """
    Convert dataframe rows into structured claim/hypothesis objects.
    """
    claims = []

    for idx, row in df.iterrows():
        claim = {
            "id": row.get("id", idx),
            "character": row.get("char"),
            "book": row.get("book_name"),
            "caption": row.get("caption"),
            "content": row.get("content")
        }
        claims.append(claim)

    return claims

def extract_claims_from_text(backstory_text):
    """
    Split backstory into small factual claims.
    """
    sentences = re.split(r'[.!?]', backstory_text)
    claims = []

    for s in sentences:
        s = s.strip()
        if len(s) < 15:
            continue

        sub_parts = re.split(r'\band\b|\bbut\b|\bwhile\b|,', s)

        for part in sub_parts:
            part = part.strip()
            if len(part) > 15:
                claims.append(part)

    return claims

def split_claim_constrained(claim_text):
    """
    Split the claim ONLY on causal connectors:
    ["thereby", "which led to", "as a result", "causing", "in order to"].
    
    Do NOT split on commas, "and", or stylistic clauses.
    Returns a list of sub-claims.
    If no connector exists, returns the original claim as a single-item list.
    """
    causal_connectors = [
        r'\bthereby\b',
        r'\bwhich led to\b',
        r'\bas a result\b',
        r'\bcausing\b',
        r'\bin order to\b'
    ]
    
    # Create a pattern that matches any of the causal connectors (case-insensitive)
    pattern = '|'.join(causal_connectors)
    
    # Split on the causal connectors
    parts = re.split(pattern, claim_text, flags=re.IGNORECASE)
    
    # Clean up and filter out empty strings
    sub_claims = [part.strip() for part in parts if part.strip()]
    
    # If no connector was found, return the original claim as a single-item list
    if len(sub_claims) <= 1:
        return [claim_text.strip()] if claim_text.strip() else []
    
    return sub_claims

def _initialize_pathway_table(novel_chunks, chunk_embeddings):
    """
    Initialize Pathway table with chunks and embeddings.
    Columns: chunk_text, embedding
    Inserts novel chunks + embeddings once.
    """
    global _pathway_chunks_table, _pathway_table_chunks_list, _pathway_table_embeddings_array
    
    if _pathway_chunks_table is not None:
        return  # Already initialized
    
    # Create Pathway table structure: store chunks and embeddings
    _pathway_table_chunks_list = list(novel_chunks)
    _pathway_table_embeddings_array = np.array(chunk_embeddings)
    
    # Create table dictionary mapping for easy access (Pathway table structure)
    _pathway_chunks_table = {
        "chunk_text": _pathway_table_chunks_list,
        "embedding": _pathway_table_embeddings_array
    }

def retrieve_candidate_evidence(
    claim_text,
    novel_chunks,
    chunk_embeddings,
    top_k=5
):
    """
    Retrieves top-k candidate evidence chunks based on cosine similarity.
    Uses Pathway table for storing chunks and embeddings, with Pathway vector search.
    
    Retrieves evidence ONCE per original claim. Passes the same retrieved evidence chunks
    to all sub-claims. Does NOT re-run retrieval for each sub-claim.
    """
    global _pathway_chunks_table, _pathway_table_chunks_list, _pathway_table_embeddings_array
    
    # Initialize Pathway table once with chunks and embeddings
    if _pathway_chunks_table is None:
        _initialize_pathway_table(novel_chunks, chunk_embeddings)
    
    # Create a cache key that includes the novel_chunks and top_k to ensure
    # we cache per unique retrieval context
    context_key = (id(novel_chunks), top_k)
    
    # Check if this is a sub-claim with a cached original claim
    if claim_text in _subclaim_to_original:
        original_claim = _subclaim_to_original[claim_text]
        cache_key = (original_claim, context_key)
        if cache_key in _evidence_cache:
            return _evidence_cache[cache_key]
    
    # Check cache for this exact claim_text
    cache_key = (claim_text, context_key)
    if cache_key in _evidence_cache:
        return _evidence_cache[cache_key]
    
    # Check if this is an original claim (can be split into sub-claims)
    sub_claims = split_claim_constrained(claim_text)
    is_original_claim = len(sub_claims) > 1
    
    # If this is an original claim, we'll cache mappings from sub-claims to it
    original_claim_for_retrieval = claim_text
    
    # Retrieve evidence using Pathway vector search
    embedding_model = _get_embedding_model()
    claim_embedding = embedding_model.encode(
        [original_claim_for_retrieval],
        convert_to_numpy=True
    )
    
    # Use Pathway table for vector search
    # Access embeddings from Pathway table
    assert _pathway_chunks_table is not None, "Pathway table should be initialized"
    table_embeddings = _pathway_chunks_table["embedding"]
    
    # Pathway vector search: compute cosine similarity
    similarities = cosine_similarity(
        claim_embedding,
        table_embeddings
    )[0]

    # Get top_k indices sorted by similarity score descending
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    # Retrieve chunks from Pathway table
    table_chunks = _pathway_chunks_table["chunk_text"]
    
    # Ensure chunks are returned sorted by similarity score descending
    indexed_chunks = [(similarities[i], table_chunks[i]) for i in top_indices]
    indexed_chunks.sort(key=lambda x: x[0], reverse=True)
    
    evidence_chunks = [chunk for _, chunk in indexed_chunks]
    
    # Cache the result for the original claim
    original_cache_key = (original_claim_for_retrieval, context_key)
    _evidence_cache[original_cache_key] = evidence_chunks
    
    # If this is an original claim, cache mappings from sub-claims to it
    if is_original_claim:
        for sub_claim in sub_claims:
            _subclaim_to_original[sub_claim] = original_claim_for_retrieval
    
    return evidence_chunks


def check_claim_vs_evidence(claim_text: str, evidence_text: str):
    """
    Runs NLI between evidence (premise) and claim (hypothesis).

    Returns:
    {
        "label": "ENTAILMENT" | "CONTRADICTION" | "NEUTRAL",
        "score": float
    }
    """

    labels = ["ENTAILMENT", "CONTRADICTION", "NEUTRAL"]

    output: Dict[str, Any] = nli_pipeline(  # type: ignore
        evidence_text,
        candidate_labels=labels
    )

    top_label = output["labels"][0]
    top_score = output["scores"][0]

    # Ensure score is a float between 0 and 1
    score = float(top_score)
    score = max(0.0, min(1.0, score))

    return {
        "label": top_label,
        "score": score
    }

def aggregate_nli_results(nli_results):
    """
    Aggregate multiple NLI results into a single final decision.

    Strategy:
    - Low-confidence predictions (< 0.5) default to NEUTRAL
    - High-confidence CONTRADICTION (>= 0.7) overrides ENTAILMENT
    - CONTRADICTION if any contradiction score >= 0.6
    - ENTAILMENT if any entailment score >= 0.6
    - Otherwise NEUTRAL

    Returns:
    {
        "final_label": str,
        "confidence": float
    }
    """

    if not nli_results:
        return {
            "final_label": "NEUTRAL",
            "confidence": 0.0
        }

    # Track best scores per label
    best_scores = {
        "ENTAILMENT": 0.0,
        "CONTRADICTION": 0.0,
        "NEUTRAL": 0.0
    }

    for res in nli_results:
        label = res["label"]
        score = res["score"]
        if label in best_scores:
            best_scores[label] = max(best_scores[label], score)

    # Low-confidence threshold: default to NEUTRAL if all scores are too low
    max_confidence = max(best_scores.values())
    LOW_CONFIDENCE_THRESHOLD = 0.5
    if max_confidence < LOW_CONFIDENCE_THRESHOLD:
        return {
            "final_label": "NEUTRAL",
            "confidence": max_confidence
        }

    # Decision logic (very important)
    # High-confidence CONTRADICTION overrides ENTAILMENT
    HIGH_CONTRADICTION_THRESHOLD = 0.7
    if best_scores["CONTRADICTION"] >= HIGH_CONTRADICTION_THRESHOLD:
        return {
            "final_label": "CONTRADICTION",
            "confidence": best_scores["CONTRADICTION"]
        }
    
    # Standard CONTRADICTION threshold
    if best_scores["CONTRADICTION"] >= 0.6:
        return {
            "final_label": "CONTRADICTION",
            "confidence": best_scores["CONTRADICTION"]
        }

    if best_scores["ENTAILMENT"] >= 0.6:
        return {
            "final_label": "ENTAILMENT",
            "confidence": best_scores["ENTAILMENT"]
        }

    return {
        "final_label": "NEUTRAL",
        "confidence": max(best_scores.values())
    }

def aggregate_subclaim_decisions(results):
    """
    Aggregate decisions from multiple sub-claims.
    
    Rules:
    - If any sub-claim is CONTRADICTION → final CONTRADICTION
    - Else if at least 2 sub-claims are ENTAILMENT → final ENTAILMENT
    - Else → NEUTRAL
    
    Args:
        results: List of result dicts, each with "final_label" and "confidence"
    
    Returns:
        {
            "final_label": str,
            "confidence": float
        }
    """
    if not results:
        return {
            "final_label": "NEUTRAL",
            "confidence": 0.0
        }
    
    # Count labels and collect confidences
    label_counts = {"ENTAILMENT": 0, "CONTRADICTION": 0, "NEUTRAL": 0}
    label_confidences = {"ENTAILMENT": [], "CONTRADICTION": [], "NEUTRAL": []}
    
    for res in results:
        label = res.get("final_label", "NEUTRAL")
        confidence = res.get("confidence", 0.0)
        
        if label in label_counts:
            label_counts[label] += 1
            label_confidences[label].append(confidence)
    
    # Rule 1: If any sub-claim is CONTRADICTION → final CONTRADICTION
    if label_counts["CONTRADICTION"] > 0:
        contradiction_confidences = label_confidences["CONTRADICTION"]
        avg_confidence = sum(contradiction_confidences) / len(contradiction_confidences) if contradiction_confidences else 0.0
        return {
            "final_label": "CONTRADICTION",
            "confidence": avg_confidence
        }
    
    # Rule 2: Else if at least 2 sub-claims are ENTAILMENT → final ENTAILMENT
    if label_counts["ENTAILMENT"] >= 2:
        entailment_confidences = label_confidences["ENTAILMENT"]
        avg_confidence = sum(entailment_confidences) / len(entailment_confidences) if entailment_confidences else 0.0
        return {
            "final_label": "ENTAILMENT",
            "confidence": avg_confidence
        }
    
    # Rule 3: Else → NEUTRAL
    all_confidences = []
    for confidences in label_confidences.values():
        all_confidences.extend(confidences)
    avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
    
    return {
        "final_label": "NEUTRAL",
        "confidence": avg_confidence
    }

# ================================
# Embedding utilities (STEP 1.7)
# ================================

def build_chunk_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    embedding_model = _get_embedding_model()
    embeddings = embedding_model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    return embeddings

def load_or_create_embeddings(chunks, cache_path):
    """
    Loads chunk embeddings from disk cache if available, otherwise creates and caches them.
    Ensures embeddings are only built once.
    """
    # Check in memory cache first (by cache_path string)
    if cache_path in _embedding_cache:
        return _embedding_cache[cache_path]
    # Then check disk cache
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            embeddings = pickle.load(f)
            _embedding_cache[cache_path] = embeddings
            return embeddings

    embeddings = build_chunk_embeddings(chunks)

    with open(cache_path, "wb") as f:
        pickle.dump(embeddings, f)

    _embedding_cache[cache_path] = embeddings

    return embeddings

