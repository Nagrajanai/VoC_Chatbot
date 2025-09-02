import os
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
import gdrive
import transcribe
from helpers import retrieve_from_pinecone

router = APIRouter()

FOLDER_ID = "13FcUYnLMFefjFw6G3_7hxcUVvUA75oCJ"
PROCESSED_JSON = "processed_files_content.json"

class ProcessSummaryResponse(BaseModel):
    processed_files: list
    skipped_files: list
    global_summary: dict
    speakers: dict
    error: Optional[str] = None

@router.post("/process/drive", response_model=ProcessSummaryResponse)
def process_drive_files():
    print("🚀 [START] Drive processing pipeline")

    processed = gdrive.load_processed()
    print(f"[INFO] Currently {len(processed)} files already in JSON.")

    unprocessed_files = gdrive.get_unprocessed_files(FOLDER_ID)
    print(f"[INFO] Found {len(unprocessed_files)} unprocessed MP3 files in Drive.")

    processed_files = []
    skipped_files = list(processed.keys())

    if not unprocessed_files:
        print("✅ [INFO] No new MP3 files found. All files are already processed.")
    else:
        for file in unprocessed_files:
            file_id = file['id']
            file_name = file['title']

            print(f"\n➡️ [CHECK] File: {file_name} (ID: {file_id})")

            if file_id in processed:
                print(f"⏭️ [SKIP] Already processed → {file_name}")
                continue

            print(f"📥 [DOWNLOAD] Downloading temporarily: {file_name}")
            temp_path = gdrive.download_temp(file_id, file_name)

            try:
                print(f"📝 [TRANSCRIBE] Converting audio → text: {file_name}")
                transcribe.process_single_file(temp_path)

                print(f"📤 [STORE] Saving transcript to Pinecone: {file_name}")

                # ✅ Add to JSON after successful store
                processed[file_id] = file_name
                processed_files.append(file_name)

                print(f"✅ [DONE] Successfully processed: {file_name}")
            except Exception as e:
                print(f"❌ [ERROR] Failed to process {file_name}: {e}")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    print(f"🗑️ [DELETE] Removed temporary file: {temp_path}")

        gdrive.save_processed(processed)
        print(f"\n📂 [SAVE] Updated {PROCESSED_JSON} with {len(processed)} total entries.")

    # ✅ Always generate summary after processing
    try:
        summary = gdrive.generate_calls_summary(FOLDER_ID)
        global_summary = summary["global"]
        speakers = summary["speakers"]
    except Exception as e:
        print(f"❌ [ERROR] Failed to generate summary: {e}")
        return {
            "processed_files": processed_files,
            "skipped_files": skipped_files,
            "global_summary": {},
            "speakers": {},
            "error": str(e)
        }

    print("🏁 [END] Drive processing pipeline\n")

    return {
        "processed_files": processed_files,
        "skipped_files": skipped_files,
        "global_summary": global_summary,
        "speakers": speakers
    }

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    query: str
    answer: str

@router.post("/retrieve")
def retrieve_answer(request: QueryRequest):
    answer, contexts, history = retrieve_from_pinecone(request.question)

    return {
        "query": request.question,
        "answer": answer,
        "used_contexts": contexts,
        "history_count": len(history)
    }
