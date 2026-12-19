import json
import os
import joblib
import pandas as pd
import requests

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "bge-m3")
BATCH_SIZE = 32

_session = requests.Session()
_session.trust_env = False


def create_embedding(text_list):
    """Generate embeddings for a list of strings via Ollama."""
    embeddings = []
    for i in range(0, len(text_list), BATCH_SIZE):
        batch = text_list[i : i + BATCH_SIZE]
        r = _session.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": batch},
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        if "embeddings" not in data:
            raise ValueError(f"Unexpected Ollama embed response: {data}")
        embeddings.extend(data["embeddings"])
    return embeddings


def chunk_segments(segments, max_chars=650, max_duration=45.0, overlap_chars=140, overlap_seconds=10.0):
    """Group short Whisper segments into overlapping passage chunks within one video."""
    chunks = []
    n = len(segments)
    i = 0
    while i < n:
        start_idx = i
        cur_chars = 0
        start_time = float(segments[i]["start"])
        texts = []
        while i < n:
            seg_text = " ".join(str(segments[i]["text"]).split())
            seg_end = float(segments[i]["end"])
            if texts and (cur_chars + len(seg_text) + 1 > max_chars or (seg_end - start_time) > max_duration):
                break
            if seg_text:
                texts.append(seg_text)
                cur_chars += len(seg_text) + 1
            i += 1

        if texts:
            chunks.append({
                "number": str(segments[start_idx]["number"]).strip(),
                "title": " ".join(str(segments[start_idx]["title"]).split()),
                "start": float(segments[start_idx]["start"]),
                "end": float(segments[i - 1]["end"]),
                "text": " ".join(texts),
            })

        if i >= n:
            break

        if i - start_idx <= 2:
            next_idx = i
        else:
            ov_chars = 0
            next_idx = i
            while next_idx - 1 > start_idx:
                cand = next_idx - 1
                cand_len = len(str(segments[cand]["text"]).strip()) + 1
                cand_dur = float(segments[i - 1]["end"]) - float(segments[cand]["start"])
                if ov_chars + cand_len > overlap_chars or cand_dur > overlap_seconds:
                    break
                ov_chars += cand_len
                next_idx = cand
            if next_idx <= start_idx:
                next_idx = start_idx + 1
        i = next_idx

    return chunks


def main():
    if not os.path.isdir("jsons"):
        raise FileNotFoundError("Directory 'jsons' not found. Run create_chunks.py first.")

    json_files = sorted(f for f in os.listdir("jsons") if f.endswith(".json"))
    if not json_files:
        raise FileNotFoundError("No .json files found in 'jsons/'.")

    my_dicts = []
    chunk_id = 0

    for json_file in json_files:
        with open(os.path.join("jsons", json_file), encoding="utf-8") as f:
            content = json.load(f)

        raw_chunks = content.get("chunks", [])
        if not raw_chunks:
            continue

        grouped_chunks = chunk_segments(raw_chunks)
        print(f"Creating embeddings for {json_file} ({len(raw_chunks)} segments -> {len(grouped_chunks)} chunks)")

        embed_inputs = [f"Video {c['number']}: {c['title']}\n{c['text']}" for c in grouped_chunks]
        embeddings = create_embedding(embed_inputs)

        for chunk, emb in zip(grouped_chunks, embeddings):
            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = emb
            chunk_id += 1
            my_dicts.append(chunk)

    df = pd.DataFrame.from_records(my_dicts)
    joblib.dump(df, "embeddings.joblib")
    print(f"Saved {len(df)} chunks to embeddings.joblib")


if __name__ == "__main__":
    main()
