import os
import pandas as pd
from typing import Dict, Any, List

class ContextBuilder:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        self._load_datasets()

    def _load_datasets(self):
        def _read_csv(filename: str) -> pd.DataFrame:
            path = os.path.join(self.dataset_dir, filename)
            if os.path.exists(path):
                return pd.read_csv(path)
            return pd.DataFrame()

        self.users_df = _read_csv("users.csv")
        self.groups_df = _read_csv("groups.csv")
        self.group_members_df = _read_csv("group_members.csv")
        self.business_accounts_df = _read_csv("business_accounts.csv")
        self.user_business_history_df = _read_csv("user_business_history.csv")
        self.daily_summary_df = _read_csv("daily_notification_summary.csv")
        self.images_df = _read_csv("images.csv")
        self.voice_notes_df = _read_csv("voice_notes.csv")

    def build_context(self, row: pd.Series) -> Dict[str, Any]:
        """
        Builds a comprehensive contextual dictionary for a single message row.
        """
        msg_id = str(row.get("message_id", ""))
        user_id = str(row.get("user_id", ""))
        conv_type = str(row.get("conversation_type", ""))
        group_id = str(row.get("group_id", "")) if pd.notna(row.get("group_id")) else ""
        business_id = str(row.get("business_id", "")) if pd.notna(row.get("business_id")) else ""
        sender_user_id = str(row.get("sender_user_id", "")) if pd.notna(row.get("sender_user_id")) else ""
        created_at = str(row.get("created_at", ""))
        message_text = str(row.get("message_text", "")) if pd.notna(row.get("message_text")) else ""
        media_type = str(row.get("media_type", "")) if pd.notna(row.get("media_type")) else ""
        media_id = str(row.get("media_id", "")) if pd.notna(row.get("media_id")) else ""
        forwarded_count = int(row.get("forwarded_count", 0)) if pd.notna(row.get("forwarded_count")) else 0

        # User profile & behavior
        user_info = {}
        if not self.users_df.empty and "user_id" in self.users_df.columns:
            u_match = self.users_df[self.users_df["user_id"] == user_id]
            if not u_match.empty:
                user_info = u_match.iloc[0].to_dict()

        # Check quiet hours / DND window
        dnd_window = str(user_info.get("do_not_disturb_window", ""))
        is_quiet_hours = False
        if dnd_window and " " in created_at:
            time_part = created_at.split(" ")[-1]
            try:
                msg_hour = int(time_part.split(":")[0])
                if "-" in dnd_window:
                    start_h, end_h = map(int, dnd_window.split("-"))
                    if start_h > end_h:  # e.g., 22-07
                        is_quiet_hours = (msg_hour >= start_h or msg_hour < end_h)
                    else:
                        is_quiet_hours = (start_h <= msg_hour < end_h)
            except Exception:
                pass

        # Daily notification load
        daily_load = {}
        if not self.daily_summary_df.empty and "user_id" in self.daily_summary_df.columns:
            date_str = created_at.split(" ")[0] if " " in created_at else created_at
            d_match = self.daily_summary_df[(self.daily_summary_df["user_id"] == user_id) & (self.daily_summary_df["date"] == date_str)]
            if not d_match.empty:
                daily_load = d_match.iloc[0].to_dict()

        # Group context
        group_info = {}
        member_info = {}
        if conv_type == "group" or group_id:
            if not self.groups_df.empty and "group_id" in self.groups_df.columns:
                g_match = self.groups_df[self.groups_df["group_id"] == group_id]
                if not g_match.empty:
                    group_info = g_match.iloc[0].to_dict()

            if not self.group_members_df.empty and "group_id" in self.group_members_df.columns:
                gm_match = self.group_members_df[(self.group_members_df["group_id"] == group_id) & (self.group_members_df["user_id"] == user_id)]
                if not gm_match.empty:
                    member_info = gm_match.iloc[0].to_dict()

        # Business context
        business_info = {}
        user_biz_history = {}
        if conv_type == "business" or business_id:
            if not self.business_accounts_df.empty and "business_id" in self.business_accounts_df.columns:
                b_match = self.business_accounts_df[self.business_accounts_df["business_id"] == business_id]
                if not b_match.empty:
                    business_info = b_match.iloc[0].to_dict()

            if not self.user_business_history_df.empty and "business_id" in self.user_business_history_df.columns:
                ubh_match = self.user_business_history_df[(self.user_business_history_df["user_id"] == user_id) & (self.user_business_history_df["business_id"] == business_id)]
                if not ubh_match.empty:
                    user_biz_history = ubh_match.iloc[0].to_dict()

        # Media path resolution
        media_file_path = ""
        if media_type == "image" and media_id and not self.images_df.empty:
            img_match = self.images_df[self.images_df["image_id"] == media_id]
            if not img_match.empty:
                media_file_path = str(img_match.iloc[0]["file_path"])
        elif media_type == "voice" and media_id and not self.voice_notes_df.empty:
            vn_match = self.voice_notes_df[self.voice_notes_df["voice_note_id"] == media_id]
            if not vn_match.empty:
                media_file_path = str(vn_match.iloc[0]["file_path"])

        is_direct_mention = False
        if user_id and f"@{user_id}" in message_text:
            is_direct_mention = True
        elif "@u_" in message_text:
            is_direct_mention = True

        return {
            "message_id": msg_id,
            "user_id": user_id,
            "conversation_type": conv_type,
            "group_id": group_id,
            "business_id": business_id,
            "sender_user_id": sender_user_id,
            "created_at": created_at,
            "message_text": message_text,
            "media_type": media_type,
            "media_id": media_id,
            "media_file_path": media_file_path,
            "forwarded_count": forwarded_count,
            "user_info": user_info,
            "is_quiet_hours": is_quiet_hours,
            "is_direct_mention": is_direct_mention,
            "daily_load": daily_load,
            "group_info": group_info,
            "member_info": member_info,
            "business_info": business_info,
            "user_biz_history": user_biz_history,
        }
