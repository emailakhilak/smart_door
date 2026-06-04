import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from deepface import DeepFace
import numpy as np
from database.db_manager import get_all_known_visitors

# ─────────────────────────────────────────────
# THRESHOLDS
# ─────────────────────────────────────────────

# A stored embedding must score above this to count as a vote
VOTE_THRESHOLD = 0.35

# At least this fraction of stored embeddings must vote YES
# For 20 embeddings: 0.40 means at least 8 must match
VOTE_FRACTION_REQUIRED = 0.50

# Top-K: use best K matches for average score calculation
TOP_K = 5

# Final confidence thresholds for announcement
CONFIRMED_THRESHOLD      = 92   # "Akhila is at the door"
POSSIBLE_MATCH_THRESHOLD = 84   # "Possible match: Akhila"

def get_embedding(face_img):
    """
    Generate FaceNet embedding from face image.
    Returns 128-number numpy array or None.
    """
    try:
        result = DeepFace.represent(
            face_img,
            model_name="Facenet",
            enforce_detection=False
        )
        return np.array(result[0]['embedding'])
    except Exception as e:
        print(f"Embedding error: {e}")
        return None

def cosine_similarity(a, b):
    """
    Cosine similarity between two vectors.
    Returns value between 0 and 1.
    1.0 = identical, 0.0 = completely different.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(a, b) / (norm_a * norm_b)

def identify_face(face_img):
    """
    Identify a face using Top-K average + Voting strategy.

    Steps:
    1. Generate embedding for detected face
    2. Compare against ALL stored embeddings
    3. For each stored person, calculate:
       - Top-K average score (best 5 matches averaged)
       - Vote count (how many embeddings scored above threshold)
    4. Person must pass BOTH checks to be identified
    5. Returns (name, confidence) or ("Unknown", score)

    Why this works for siblings:
    - Brother might score high against 1-2 embeddings (max would fail)
    - But brother won't score high against 8+ embeddings (voting catches this)
    - You will consistently score high against most embeddings
    """
    embedding = get_embedding(face_img)
    if embedding is None:
        return "Unknown", 0

    known_visitors = get_all_known_visitors()
    if not known_visitors:
        return "Unknown", 0

    # Group embeddings by person name
    person_embeddings = {}
    for name, stored_emb in known_visitors:
        if name not in person_embeddings:
            person_embeddings[name] = []
        person_embeddings[name].append(stored_emb)

    best_name       = "Unknown"
    best_confidence = 0

    for person_name, embeddings_list in person_embeddings.items():
        # Calculate similarity against all stored embeddings
        scores = [
            cosine_similarity(embedding, stored)
            for stored in embeddings_list
        ]

        total_embeddings = len(scores)

        # ── Strategy 1: Top-K Average ──
        # Take the best K scores and average them
        # This is more reliable than max (ignores outlier high scores)
        top_k_scores = sorted(scores, reverse=True)[:TOP_K]
        top_k_avg    = np.mean(top_k_scores)

        # ── Strategy 2: Voting ──
        # Count how many embeddings scored above threshold
        votes          = sum(1 for s in scores if s >= VOTE_THRESHOLD)
        vote_fraction  = votes / total_embeddings
        voting_passed  = vote_fraction >= VOTE_FRACTION_REQUIRED

        # Debug output — helps tune thresholds
        print(f"  [{person_name}] "
              f"top{TOP_K}_avg={top_k_avg:.3f} "
              f"votes={votes}/{total_embeddings} "
              f"({vote_fraction:.0%}) "
              f"voting={'PASS' if voting_passed else 'FAIL'}")

        # ── Both must pass ──
        # Top-K average must be high AND enough votes
        confidence = round(top_k_avg * 100)

        if voting_passed and confidence > best_confidence:
            best_confidence = confidence
            best_name       = person_name

    # If no person passed voting, mark as unknown
    if best_name == "Unknown" or best_confidence < POSSIBLE_MATCH_THRESHOLD:
        return "Unknown", best_confidence

    if best_confidence >= CONFIRMED_THRESHOLD:
        return best_name, best_confidence
    else:
        return f"Possible match: {best_name}", best_confidence