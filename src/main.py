# src/main.py
import csv
import os
import pandas as pd
from collections import defaultdict

from material import load_all_novels
from processing import (
    load_hypotheses,
    extract_claims_from_df,
    retrieve_candidate_evidence,
    check_claim_vs_evidence,
    aggregate_nli_results,
    load_or_create_embeddings
)




if __name__ == "__main__":

    # STEP 1: Resolve base paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    BOOKS_DIR = os.path.join(BASE_DIR, "..", "Data", "books")
    CSV_PATH = os.path.join(BASE_DIR, "..", "Data", "csv", "test (1).csv")

    # STEP 2: Load novels + chunks
    print("Loading novels...")
    novels = load_all_novels(BOOKS_DIR, chunk_size=5)

    all_chunks = []
    for chunks in novels.values():
        all_chunks.extend(chunks)

    print(f"Total evidence chunks loaded: {len(all_chunks)}")

    # ----------------------------
    # STEP 2b: Load/create embeddings
    # ----------------------------
    CACHE_PATH = os.path.join(BASE_DIR, "..", "output", "chunk_embeddings.pkl")

    print("Loading / creating chunk embeddings...")
    
    chunk_embeddings = load_or_create_embeddings(
        all_chunks,
        CACHE_PATH,
    )

    print("Embeddings ready.")

    # ----------------------------
    # STEP 3: Load hypotheses CSV
    # ----------------------------
    df = load_hypotheses(CSV_PATH)
    hypotheses = extract_claims_from_df(df)

    print(f"Total hypotheses loaded: {len(hypotheses)}")

    # ----------------------------
    # STEP 4: Setup output directory
    # ----------------------------
    OUTPUT_DIR = os.path.join(BASE_DIR, ".", "output")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    OUTPUT_PATH = os.path.join(OUTPUT_DIR, "results_test.csv")

    results = []

    print("\nRunning full hypothesis evaluation...\n")

    for idx, hyp in enumerate(hypotheses, start=1):
        claim_text = hyp["content"]

        print(f"[{idx}/{len(hypotheses)}] Processing hypothesis ID {hyp['id']}")

        # 1. Retrieve candidate evidence
        candidate_evidence = retrieve_candidate_evidence(
            claim_text,
            all_chunks,
            chunk_embeddings,
            top_k=2
        )

        # 2. Run NLI
        nli_results = []

        for ev in candidate_evidence:
            # Truncate evidence text to max 300 characters for NLI processing
            ev_truncated = ev[:300] if len(ev) > 300 else ev
            res = check_claim_vs_evidence(claim_text, ev_truncated)
            nli_results.append(res)

        # Format individual NLI results as label:score pairs
        evidence_decisions = ", ".join([f"{res['label']}:{res['score']}" for res in nli_results])

        # 3. Aggregate decision
        final_decision = aggregate_nli_results(nli_results)

        # 4. Store result
        results.append({
            "hypothesis_id": hyp["id"],
            "book": hyp["book"],
            "character": hyp["character"],
            "caption": hyp["caption"],
            "claim": claim_text,
            "final_label": final_decision["final_label"],
            "confidence": final_decision["confidence"],
            "evidence_used": " ||| ".join(candidate_evidence),
            "evidence_decisions": evidence_decisions
        })

        # Periodic save every 5 iterations
        if idx % 5 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    # ----------------------------
    # Save results to CSV
    # ----------------------------
    if results:
        with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "hypothesis_id", "book", "character", "caption", "claim",
                "final_label", "confidence", "evidence_used", "evidence_decisions"
            ]
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )
            writer.writeheader()
            writer.writerows(results)
    else:
        print("Warning: No results to save.")

    print(f"\nDone. Results saved to: {OUTPUT_PATH}")

    # ============================================================
    # TRAIN EVALUATION (TEMP)
    # ============================================================
    print("\n" + "="*60)
    print("TRAIN EVALUATION (TEMP)")
    print("="*60)
    
    # Load train (3).csv
    TRAIN_CSV_PATH = os.path.join(BASE_DIR, "..", "Data", "csv", "train (3).csv")
    train_df = load_hypotheses(TRAIN_CSV_PATH)
    train_hypotheses = extract_claims_from_df(train_df)
    
    # Map actual labels to match pipeline output format
    label_mapping = {
        'consistent': 'ENTAILMENT',
        'contradict': 'CONTRADICTION'
    }
    
    # Get actual labels from CSV, mapped by ID for safety
    label_by_id = {}
    for idx, row in train_df.iterrows():
        hyp_id = row.get('id', idx)
        actual_label = label_mapping.get(row['label'], 'NEUTRAL')
        label_by_id[hyp_id] = actual_label
    
    print(f"\nLoaded {len(train_hypotheses)} train hypotheses")
    print("Running inference pipeline on train data...\n")
    
    # Run inference pipeline (reusing existing chunks and embeddings)
    train_predictions = []
    train_actuals = []
    train_confidences = []
    
    for idx, hyp in enumerate(train_hypotheses, start=1):
        claim_text = hyp["content"]
        hyp_id = hyp.get("id", idx)
        actual_label = label_by_id.get(hyp_id, 'NEUTRAL')
        
        if idx % 10 == 0:
            print(f"[Train {idx}/{len(train_hypotheses)}] Processing hypothesis ID {hyp['id']}")
        
        # 1. Retrieve candidate evidence
        candidate_evidence = retrieve_candidate_evidence(
            claim_text,
            all_chunks,
            chunk_embeddings,
            top_k=2
        )
        
        # 2. Run NLI
        nli_results = []
        for ev in candidate_evidence:
            ev_truncated = ev[:300] if len(ev) > 300 else ev
            res = check_claim_vs_evidence(claim_text, ev_truncated)
            nli_results.append(res)
        
        # 3. Aggregate decision
        final_decision = aggregate_nli_results(nli_results)
        predicted_label = final_decision["final_label"]
        confidence_score = final_decision["confidence"]
        
        train_predictions.append(predicted_label)
        train_actuals.append(actual_label)
        train_confidences.append(confidence_score)
    
    # Logging: Distribution of final_label across train.csv
    print("\n" + "="*60)
    print("DISTRIBUTION OF FINAL_LABEL (PREDICTED) ACROSS TRAIN.CSV")
    print("="*60)
    label_distribution = defaultdict(int)
    for predicted_label in train_predictions:
        label_distribution[predicted_label] += 1
    
    total_predictions = len(train_predictions)
    for label in sorted(label_distribution.keys()):
        count = label_distribution[label]
        percentage = (count / total_predictions * 100) if total_predictions > 0 else 0
        print(f"  {label}: {count} ({percentage:.2f}%)")
    print(f"  Total: {total_predictions}")
    
    # Logging: Average confidence per label
    print("\n" + "="*60)
    print("AVERAGE CONFIDENCE PER PREDICTED LABEL")
    print("="*60)
    confidence_by_label = defaultdict(list)
    for predicted_label, confidence_score in zip(train_predictions, train_confidences):
        confidence_by_label[predicted_label].append(confidence_score)
    
    for label in sorted(confidence_by_label.keys()):
        confidences = confidence_by_label[label]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        min_confidence = min(confidences) if confidences else 0
        max_confidence = max(confidences) if confidences else 0
        print(f"  {label}:")
        print(f"    Average: {avg_confidence:.4f}")
        print(f"    Min: {min_confidence:.4f}, Max: {max_confidence:.4f}")
        print(f"    Count: {len(confidences)}")
    print("="*60)
    
    # Build confusion matrix style summary
    confusion_dict = defaultdict(lambda: defaultdict(int))
    
    for actual, predicted in zip(train_actuals, train_predictions):
        confusion_dict[actual][predicted] += 1
    
    # Get all unique labels (both actual and predicted)
    all_labels = sorted(set(train_actuals + train_predictions))
    
    # Print confusion matrix
    print("\n" + "="*60)
    print("CONFUSION MATRIX: Predicted vs Actual")
    print("="*60)
    print(f"{'Actual \\ Predicted':<20}", end="")
    for label in all_labels:
        print(f"{label:>15}", end="")
    print(f"{'Total':>10}")
    print("-" * 60)
    
    for actual in all_labels:
        print(f"{actual:<20}", end="")
        row_total = 0
        for predicted in all_labels:
            count = confusion_dict[actual][predicted]
            print(f"{count:>15}", end="")
            row_total += count
        print(f"{row_total:>10}")
    
    # Print column totals
    print("-" * 60)
    print(f"{'Total':<20}", end="")
    col_totals = {}
    for predicted in all_labels:
        col_total = sum(confusion_dict[actual][predicted] for actual in all_labels)
        col_totals[predicted] = col_total
        print(f"{col_total:>15}", end="")
    print(f"{len(train_predictions):>10}")
    
    # Calculate accuracy
    correct = sum(1 for a, p in zip(train_actuals, train_predictions) if a == p)
    accuracy = correct / len(train_predictions) if train_predictions else 0
    
    print("\n" + "="*60)
    print(f"ACCURACY: {correct}/{len(train_predictions)} = {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("="*60)
    
    # Print per-label breakdown
    print("\nPer-label Statistics:")
    print("-" * 60)
    for label in all_labels:
        actual_count = train_actuals.count(label)
        predicted_count = train_predictions.count(label)
        correct_count = sum(1 for a, p in zip(train_actuals, train_predictions) 
                          if a == label and p == label)
        precision = correct_count / predicted_count if predicted_count > 0 else 0
        recall = correct_count / actual_count if actual_count > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{label}:")
        print(f"  Actual: {actual_count}, Predicted: {predicted_count}, Correct: {correct_count}")
        print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    print("\n" + "="*60)
    print("END TRAIN EVALUATION (TEMP)")
    print("="*60 + "\n")