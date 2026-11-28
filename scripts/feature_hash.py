"""Hash the frozen A's complete discrete sequence inputs, not instance metadata."""
import argparse
import hashlib
import json


def clean(value, default=""):
    return str(value or "").strip().lower() or default


def event_tokens(event):
    return ["evt=" + clean(event.get("event_type"), "unknown"),
            "proc=" + clean(event.get("process_family"), "unknown"),
            "result=" + clean(event.get("result"), "unknown"),
            "mapping=" + clean(event.get("mapping_role"), "unknown")] + [
                "term=" + term for term in event.get("semantic_terms") or []]


def canonical_input(episode, vocab):
    events = sorted(episode.get("sysdig_support") or [],
                    key=lambda e: (int(e.get("ts_ns") or 0), int(e.get("raw_line_number") or 0)))
    chunks = []
    for start in range(0, max(1, len(events)), 32):
        part = events[start:start + 32]
        # EmbeddingBag(mean) ignores token order but preserves multiplicity.
        bags = [sorted(vocab.get(t, 1) for t in event_tokens(e)) for e in part]
        chunks.append({"length": max(1, len(part)),
                       "event_token_ids": bags + [[0]] * (32 - len(part)),
                       "position_ids": list(range(32))})
    return {"schema": "frozen-A-complete-sequence-input-v1", "chunks": chunks}


def feature_hash(episode, vocab):
    payload = json.dumps(canonical_input(episode, vocab), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    import csv
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--vocab", required=True)
    args = parser.parse_args()
    vocab = json.load(open(args.vocab, encoding="utf-8"))
    writer = csv.writer(sys.stdout)
    writer.writerow(["window_id", "feature_hash"])
    with open(args.episodes, encoding="utf-8") as source:
        for line in source:
            if line.strip():
                episode = json.loads(line)
                writer.writerow([episode["episode_id"], feature_hash(episode, vocab)])
