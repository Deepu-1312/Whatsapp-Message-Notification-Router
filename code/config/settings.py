import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(BASE_DIR)
DATASET_DIR = os.path.join(REPO_ROOT, "dataset")

# Target auto-detection
TEST_CSV = os.path.join(DATASET_DIR, "test.csv")
MESSAGES_CSV = os.path.join(DATASET_DIR, "messages.csv")
TARGET_CSV = TEST_CSV if os.path.exists(TEST_CSV) else MESSAGES_CSV

SAMPLE_CSV = os.path.join(DATASET_DIR, "sample_messages.csv")
OUTPUT_CSV = os.path.join(DATASET_DIR, "output.csv")

USERS_CSV = os.path.join(DATASET_DIR, "users.csv")
GROUPS_CSV = os.path.join(DATASET_DIR, "groups.csv")
GROUP_MEMBERS_CSV = os.path.join(DATASET_DIR, "group_members.csv")
BUSINESS_ACCOUNTS_CSV = os.path.join(DATASET_DIR, "business_accounts.csv")
USER_BUSINESS_HISTORY_CSV = os.path.join(DATASET_DIR, "user_business_history.csv")
MESSAGE_HISTORY_CSV = os.path.join(DATASET_DIR, "message_history.csv")
MESSAGE_EVENTS_CSV = os.path.join(DATASET_DIR, "message_events.csv")
IMAGES_CSV = os.path.join(DATASET_DIR, "images.csv")
VOICE_NOTES_CSV = os.path.join(DATASET_DIR, "voice_notes.csv")
DAILY_SUMMARY_CSV = os.path.join(DATASET_DIR, "daily_notification_summary.csv")

CACHE_DIR = os.path.join(BASE_DIR, "cache")
MEDIA_CACHE_FILE = os.path.join(CACHE_DIR, "media_cache.json")
LLM_CACHE_FILE = os.path.join(CACHE_DIR, "llm_cache.json")

# Enums
ALLOWED_ACTIONS = {"notify", "digest", "mute"}
ALLOWED_MESSAGE_TYPES = {
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown"
}

REQUIRED_COLUMNS = [
    "message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"
]
