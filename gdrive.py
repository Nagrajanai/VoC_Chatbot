import os
import time
import json
import logging
from dotenv import load_dotenv
from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.oauth2 import service_account
from datetime import datetime
import tempfile

load_dotenv()

SERVICE_JSON = {
    "type": "service_account",
    "project_id": os.getenv("GCP_PROJECT_ID"),
    "private_key_id": os.getenv("GCP_PRIVATE_KEY_ID"),
    "private_key": os.getenv("GCP_PRIVATE_KEY").replace("\\n", "\n"),  # very important
    "client_email": os.getenv("GCP_CLIENT_EMAIL"),
    "client_id": os.getenv("GCP_CLIENT_ID"),
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "token_uri": "https://oauth2.googleapis.com/token",
    "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
    "client_x509_cert_url": os.getenv("GCP_CLIENT_X509_CERT_URL"),
}

# if not SERVICE_JSON or not os.path.exists(SERVICE_JSON):
#     raise RuntimeError("❌ ERROR: Service account JSON not found.")
tmp_json = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
with open(tmp_json.name, "w") as f:
    json.dump(SERVICE_JSON, f)

gauth = GoogleAuth()
gauth.settings['client_config_backend'] = 'service'
gauth.settings['service_config'] = {"client_json_file_path": tmp_json.name, "client_user_email": None}
gauth.ServiceAuth()
drive = GoogleDrive(gauth)

PROCESSED_JSON = "processed_files_content.json"
CALLS_SUMMARY_JSON = "calls_summary.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def load_processed():
    if os.path.exists(PROCESSED_JSON):
        with open(PROCESSED_JSON, "r") as f:
            return json.load(f)
    return {}

def save_processed(processed):
    with open(PROCESSED_JSON, "w") as f:
        json.dump(processed, f, indent=2)

# -----------------------
# Safe List with retry
# -----------------------
def safe_list(query):
    """List files with retry if Drive API fails."""
    while True:
        try:
            return drive.ListFile({'q': query}).GetList()
        except Exception as e:
            print(f"⚠️ [Drive API Error] {e}, retrying in 60s...")
            time.sleep(60)

# -----------------------
# Core Functions
# -----------------------
def get_unprocessed_files(folder_id):
    """Return list of unprocessed MP3 files (Drive file objects)."""
    query = f"'{folder_id}' in parents and trashed=false"

    while True:
        try:
            file_list = drive.ListFile({'q': query}).GetList()
            break
        except Exception as e:
            print(f"⚠️ Google Drive API error: {e}, retrying in 30s...")
            time.sleep(30)

    processed = load_processed()
    unprocessed = []

    for item in file_list:
        if item['mimeType'] == 'application/vnd.google-apps.folder':
            print(f"📂 Navigating into folder: {item['title']}")
            unprocessed.extend(get_unprocessed_files(item['id']))
        elif item['title'].endswith(".mp3"):
            if item['id'] not in processed:
                print(f"🎵 New MP3 found: {item['title']}")
                unprocessed.append(item)
            else:
                print(f"⏭️ Skipping already processed: {item['title']}")

    return unprocessed


def download_temp(file_id, filename):
    """Download file temporarily into /tmp directory"""
    temp_path = os.path.join("/tmp", filename)
    file_obj = drive.CreateFile({'id': file_id})
    file_obj.GetContentFile(temp_path)
    return temp_path


def get_drive_service():
    """Google Drive API service (for summary generation)."""
    service_account_info = {
        "type": "service_account",
        "project_id": os.environ["GCP_PROJECT_ID"],
        "private_key_id": os.environ["GCP_PRIVATE_KEY_ID"],
        "private_key": os.environ["GCP_PRIVATE_KEY"].replace("\\n", "\n"),
        "client_email": os.environ["GCP_CLIENT_EMAIL"],
        "client_id": os.environ["GCP_CLIENT_ID"],
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
        "client_x509_cert_url": os.environ["GCP_CLIENT_CERT_URL"],
    }
    credentials = service_account.Credentials.from_service_account_info(service_account_info)
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def list_files(service, folder_id, max_retries=5):
    results, page_token, attempt = [], None, 0
    while True:
        try:
            response = service.files().list(
                q=f"'{folder_id}' in parents and trashed=false",
                fields="nextPageToken, files(id, name, mimeType, createdTime)",
                pageToken=page_token
            ).execute(num_retries=max_retries)
            results.extend(response.get("files", []))
            page_token = response.get("nextPageToken")
            if not page_token:
                break
        except HttpError as e:
            attempt += 1
            if attempt > max_retries:
                logging.error(f"❌ Max retries exceeded for folder {folder_id}: {e}")
                break
            sleep_time = min(2**attempt, 30)
            logging.warning(f"⚠️ HttpError (attempt {attempt}) → retrying in {sleep_time}s...")
            time.sleep(sleep_time)
    return results


def collect_mp3_files(service, folder_id, speaker_name, data):
    items = list_files(service, folder_id)
    for item in items:
        if item["mimeType"] == "application/vnd.google-apps.folder":
            collect_mp3_files(service, item["id"], speaker_name, data)
        elif item["name"].endswith(".mp3"):
            created = datetime.fromisoformat(item["createdTime"].replace("Z", "+00:00"))
            call_info = {"name": item["name"], "date": created.isoformat()}

            # Update global
            if not data["global"]["first_call"] or created < datetime.fromisoformat(data["global"]["first_call"]["date"]):
                data["global"]["first_call"] = call_info
            if not data["global"]["last_call"] or created > datetime.fromisoformat(data["global"]["last_call"]["date"]):
                data["global"]["last_call"] = call_info

            # Update speaker
            if not data["speakers"][speaker_name]["first_call"] or created < datetime.fromisoformat(data["speakers"][speaker_name]["first_call"]["date"]):
                data["speakers"][speaker_name]["first_call"] = call_info
            if not data["speakers"][speaker_name]["last_call"] or created > datetime.fromisoformat(data["speakers"][speaker_name]["last_call"]["date"]):
                data["speakers"][speaker_name]["last_call"] = call_info


def generate_calls_summary(folder_id: str, output_file=CALLS_SUMMARY_JSON):
    """Scan Drive folders and create calls_summary.json"""
    service = get_drive_service()
    data = {"global": {"first_call": None, "last_call": None}, "speakers": {}}
    speakers = list_files(service, folder_id)

    for speaker in speakers:
        if speaker["mimeType"] == "application/vnd.google-apps.folder":
            speaker_name = speaker["name"]
            data["speakers"].setdefault(speaker_name, {"first_call": None, "last_call": None})
            collect_mp3_files(service, speaker["id"], speaker_name, data)

    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)

    logging.info(f"✅ {output_file} updated!")
    return data
