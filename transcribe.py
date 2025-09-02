import os
import hashlib
import time
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from mutagen.mp3 import MP3


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
LOCAL_DOWNLOAD_DIR = os.getenv("LOCAL_DOWNLOAD_DIR", "./downloads")

if not OPENAI_API_KEY or not PINECONE_API_KEY:
    print("[ERROR] Missing API keys. Check .env file!")
    exit(1)

# -----------------------
# Setup clients
# -----------------------
print("[INFO] Initializing OpenAI & Pinecone clients...")
client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

# -----------------------
# Ensure Pinecone index with dimension=1536
# -----------------------
existing_indexes = [idx["name"] for idx in pc.list_indexes()]
index_created = False

for idx_name in existing_indexes:
    desc = pc.describe_index(idx_name)
    if desc.dimension == 1024:
        print(f"[WARN] Index '{idx_name}' has dimension 1024. Deleting it...")
        pc.delete_index(idx_name)
        time.sleep(5)
    elif idx_name == INDEX_NAME and desc.dimension == 1536:
        print(f"[INFO] Pinecone index '{INDEX_NAME}' already exists with dimension 1536. Reusing it.")
        index_created = True

if not index_created:
    print(f"[INFO] Creating Pinecone index '{INDEX_NAME}' with dimension=1536...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    time.sleep(10)

index = pc.Index(INDEX_NAME)
print("[INFO] Pinecone index ready.")


def sha256_file(file_path: str):
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()

def extract_tags(text: str):
    tags = []
    tl = text.lower()
    if "lighting" in tl:
        tags.append("lighting")
    if "pricing" in tl or "price" in tl:
        tags.append("pricing-objection")
    return tags

def get_mp3_duration(file_path):
    try:
        audio = MP3(file_path)
        return int(audio.info.length)
    except:
        return 0

def get_all_mp3(local_dir):
    mp3_files = []
    for root, dirs, files in os.walk(local_dir):
        for f in files:
            if f.lower().endswith(".mp3"):
                mp3_files.append(os.path.join(root, f))
    return mp3_files

def chunk_text(text, max_words=500):
    """Split transcript into ~500 word chunks"""
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i+max_words])

def vector_exists(vector_id: str) -> bool:
    """Check if vector already exists in Pinecone"""
    res = index.fetch(ids=[vector_id])
    return len(res.vectors) > 0

def remove_empty_parent_dirs(path: str, stop_dir: str):
    """Remove empty parent directories up to stop_dir (exclusive)."""
    curr = os.path.dirname(path)
    stop_dir = os.path.abspath(stop_dir)
    while curr and os.path.abspath(curr).startswith(stop_dir):
        try:
            os.rmdir(curr)  
        except OSError:
            break  
        curr = os.path.dirname(curr)


def process_single_file(mp3_path) -> bool:
    mp3_name = os.path.basename(mp3_path)
    file_hash = sha256_file(mp3_path)

    print(f"[INFO] Processing {mp3_path}")

    # Extract speaker and call_datetime from path
    try:
        parts = mp3_path.split(os.sep)
        speaker = parts[-4]        # SalesRepName
        call_datetime = parts[-3]  # YYYY-MM-DD
    except IndexError:
        speaker = "Unknown"
        call_datetime = "Unknown"

    # Duration
    duration_sec = get_mp3_duration(mp3_path)

    # Transcribe
    with open(mp3_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )

    transcript_text = transcript.text or ""
    print("[INFO] Transcript preview:", transcript_text[:100], "...")

    if not transcript_text.strip():
        print(f"[WARN] Empty transcript for {mp3_name}. Skipping deletion for investigation.")
        return False  # don't delete so you can debug

    # Extract tags
    tags = extract_tags(transcript_text)

    # Split transcript into chunks
    chunks = list(chunk_text(transcript_text, max_words=500))
    print(f"[INFO] Transcript split into {len(chunks)} chunks")

    vectors = []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{file_hash}_{i}"

        # Skip if already exists
        if vector_exists(chunk_id):
            print(f"[SKIP] Chunk {chunk_id} already in Pinecone.")
            continue

        embedding = client.embeddings.create(
            model="text-embedding-3-small",  # ✅ 1536-dim
            input=chunk
        ).data[0].embedding

        metadata = {
            "id": chunk_id,
            "speaker": speaker,
            "call_datetime": call_datetime,
            "duration_sec": duration_sec,
            "source_drive_id": mp3_name,
            "file_hash": file_hash,
            "transcript_text": chunk,
            "tags": tags
        }
        vectors.append({
            "id": chunk_id,
            "values": embedding,
            "metadata": metadata
        })

    if vectors:
        index.upsert(vectors)
        print(f"[SUCCESS] Stored {len(vectors)} new chunks for {mp3_name} in Pinecone")
        return True
    else:
        print(f"[INFO] No new chunks to insert for {mp3_name} (already processed earlier).")
        return True

def process_new_files():
    mp3_files = get_all_mp3(LOCAL_DOWNLOAD_DIR)
    print(f"[INFO] Checking for MP3 files... Found: {len(mp3_files)}")

    for mp3_path in mp3_files:
        try:
            should_delete = process_single_file(mp3_path)
            if should_delete:
                try:
                    os.remove(mp3_path)
                    print(f"[CLEANUP] Deleted local file: {mp3_path}")
                    remove_empty_parent_dirs(mp3_path, LOCAL_DOWNLOAD_DIR)
                except Exception as de:
                    print(f"[WARN] Could not delete file {mp3_path}: {de}")
            else:
                print(f"[INFO] Keeping file for retry/debug: {mp3_path}")
        except Exception as e:
            print(f"[ERROR] Failed processing {mp3_path}: {e}")


if __name__ == "__main__":
    print("[INFO] Starting continuous monitoring for new MP3 files...\n")
    while True:
        try:
            process_new_files()
            print("[INFO] Sleeping for 60 seconds...\n")
            time.sleep(60)
        except KeyboardInterrupt:
            print("\n[INFO] Stopping script. Goodbye!")
            break
        except Exception as e:
            print(f"[ERROR] {str(e)}")
            time.sleep(60)
