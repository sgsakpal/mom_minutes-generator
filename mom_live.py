import io
import os
import time
import base64
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pydantic import BaseModel
from docx import Document

# Register the local bidirectional auto-chunking component
_CHUNKER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_chunker")
live_audio_chunker = components.declare_component("live_audio_chunker", path=_CHUNKER_DIR)

# 1. Define 10-Column Action Item & Verbatim Transcript Structure
class ActionItem(BaseModel):
    date: str
    project: str
    category: str
    item: str
    owners: str
    status: str
    version: str
    priority: str
    target_date: str
    remarks: str

class MeetingMinutes(BaseModel):
    meeting_title: str
    participants: list[str]
    transcript: str
    overview: str
    key_decisions: list[str]
    discussion_highlights: list[str]
    action_items: list[ActionItem]

def build_docx(minutes: MeetingMinutes) -> io.BytesIO:
    out_doc = Document()
    out_doc.add_heading(minutes.meeting_title, level=0)

    if minutes.participants:
        out_doc.add_paragraph(f"Participants / Speakers: {', '.join(minutes.participants)}")

    out_doc.add_heading("1. Meeting Overview", level=1)
    out_doc.add_paragraph(minutes.overview)

    out_doc.add_heading("2. Key Decisions Made", level=1)
    for d in minutes.key_decisions:
        out_doc.add_paragraph(d, style="List Bullet")

    out_doc.add_heading("3. Discussion Highlights", level=1)
    for h in minutes.discussion_highlights:
        out_doc.add_paragraph(h, style="List Bullet")

    out_doc.add_heading("4. Action Items", level=1)
    headers = ["Date", "Project", "Category", "Item", "Owner(s)", "Status", "Version", "Priority", "Target Date", "Remarks"]
    table = out_doc.add_table(rows=1, cols=10)
    table.style = "Table Grid"
    for idx, h_name in enumerate(headers):
        table.rows[0].cells[idx].text = h_name

    for act in minutes.action_items:
        row = table.add_row().cells
        row[0].text, row[1].text, row[2].text = act.date, act.project, act.category
        row[3].text, row[4].text, row[5].text = act.item, act.owners, act.status
        row[6].text, row[7].text, row[8].text, row[9].text = act.version, act.priority, act.target_date, act.remarks

    out_doc.add_heading("5. Full Recorded Transcript", level=1)
    out_doc.add_paragraph(minutes.transcript)

    buf = io.BytesIO()
    out_doc.save(buf)
    buf.seek(0)
    return buf

def rename_speaker_in_minutes(minutes: MeetingMinutes, old_label: str, new_name: str) -> MeetingMinutes:
    if not old_label.strip() or not new_name.strip():
        return minutes

    updated_transcript = minutes.transcript.replace(old_label, new_name)
    updated_overview = minutes.overview.replace(old_label, new_name)
    updated_decisions = [d.replace(old_label, new_name) for d in minutes.key_decisions]
    updated_highlights = [h.replace(old_label, new_name) for h in minutes.discussion_highlights]

    updated_actions = []
    for act in minutes.action_items:
        act_dict = act.model_dump()
        act_dict["owners"] = act_dict["owners"].replace(old_label, new_name)
        act_dict["item"] = act_dict["item"].replace(old_label, new_name)
        act_dict["remarks"] = act_dict["remarks"].replace(old_label, new_name)
        updated_actions.append(ActionItem(**act_dict))

    updated_participants = [
        new_name if p.strip() == old_label.strip() else p for p in minutes.participants
    ]
    if new_name not in updated_participants:
        updated_participants.append(new_name)

    return MeetingMinutes(
        meeting_title=minutes.meeting_title,
        participants=updated_participants,
        transcript=updated_transcript,
        overview=updated_overview,
        key_decisions=updated_decisions,
        discussion_highlights=updated_highlights,
        action_items=updated_actions,
    )

def process_or_merge_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/webm",
    existing_minutes: MeetingMinutes | None = None,
    speaker_hints: str = "",
) -> MeetingMinutes:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

    speaker_instruction = (
        f"KNOWN SPEAKERS / PARTICIPANTS IN THIS MEETING: {speaker_hints}. "
        "Use these names whenever you can identify them by voice, context, or when someone addresses them by name. "
        "For any unidentified voices, label them clearly as 'Speaker 1', 'Speaker 2', etc."
        if speaker_hints.strip()
        else "Identify distinct speakers as 'Speaker 1', 'Speaker 2', etc., unless their names are spoken during the conversation."
    )

    if existing_minutes is None:
        prompt = f"""
        Listen carefully to this meeting audio recording and perform two tasks:
        1. {speaker_instruction} Transcribe everything spoken accurately into the 'transcript' field with speaker labels before each turn (e.g., 'Sagar: ...' or 'Speaker 1: ...'). If the clip is silent or background noise only, write '[Silence]'.
        2. List all identified participants/speakers in the 'participants' field.
        3. Convert the discussion into formal Minutes of Meeting with a title, overview, key decisions, discussion highlights, and all action items.
        For each action item, populate: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
        Use 'TBD' if any field is not mentioned.
        """
    else:
        existing_json = existing_minutes.model_dump_json(indent=2)
        prompt = f"""
        You are updating an ongoing meeting's Minutes of Meeting with a NEW live audio chunk.
        
        EXISTING MINUTES (JSON):
        {existing_json}

        SPEAKER CONTEXT:
        {speaker_instruction}

        INSTRUCTIONS:
        1. Transcribe the NEW audio chunk accurately with speaker labels. Append this new transcription chronologically to the existing 'transcript' field (separated by a newline). If the new audio chunk is silent, keep the existing transcript unchanged.
        2. Update the 'participants' list with any newly identified speakers.
        3. Merge the new discussion into the existing Minutes:
           - Keep or refine the 'meeting_title' and update the 'overview' so it covers the entire meeting so far.
           - Keep all previous 'key_decisions' and 'discussion_highlights', and add any new ones from this chunk (avoid duplicates).
           - Keep all previous 'action_items' and append any new action items (or update status/owner/deadline if an existing item was clarified).
        For any missing metadata fields in action items, use 'TBD'.
        """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash"]
    last_error = None

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                ],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": MeetingMinutes,
                },
            )
            if response.usage_metadata:
                st.session_state["live_tokens"] = st.session_state.get("live_tokens", 0) + (
                    response.usage_metadata.total_token_count or 0
                )
            st.session_state["last_pushed_at"] = datetime.now().strftime("%I:%M:%S %p")
            return response.parsed
        except Exception as e:
            last_error = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                time.sleep(2)
                continue
            raise e

    raise last_error

        # Full-Width Editable 10-Column Action Items & Download
        st.markdown("### ✅ Action Items (10-Column Tracker — Click any cell to edit, add, or delete rows)")
        raw_actions = [act.model_dump() for act in m.action_items]
        
        edited_actions = st.data_editor(
            raw_actions,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "project": st.column_config.TextColumn("Project"),
                "category": st.column_config.TextColumn("Category"),
                "item": st.column_config.TextColumn("Item", width="large"),
                "owners": st.column_config.TextColumn("Owner(s)"),
                "status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["Open", "In Progress", "Completed", "Blocked", "TBD"],
                    default="Open",
                ),
                "version": st.column_config.TextColumn("Version"),
                "priority": st.column_config.SelectboxColumn(
                    "Priority",
                    options=["High", "Medium", "Low", "TBD"],
                    default="Medium",
                ),
                "target_date": st.column_config.TextColumn("Target Date"),
                "remarks": st.column_config.TextColumn("Remarks", width="medium"),
            },
            key=f"action_editor_{hash(m.transcript)}",
        )

        # Rebuild MeetingMinutes with your edited rows so both session state & Word export stay in sync
        updated_action_objs = [
            ActionItem(
                date=str(row.get("date") or "TBD"),
                project=str(row.get("project") or "TBD"),
                category=str(row.get("category") or "TBD"),
                item=str(row.get("item") or "TBD"),
                owners=str(row.get("owners") or "TBD"),
                status=str(row.get("status") or "TBD"),
                version=str(row.get("version") or "TBD"),
                priority=str(row.get("priority") or "TBD"),
                target_date=str(row.get("target_date") or "TBD"),
                remarks=str(row.get("remarks") or "TBD"),
            )
            for row in edited_actions
        ]

        # Keep session_state updated with manual edits even if a new audio chunk arrives later
        if updated_action_objs != m.action_items:
            m.action_items = updated_action_objs
            st.session_state["live_minutes"] = m

        docx_buf = build_docx(m)
        st.download_button(
            label="📥 Download Edited Minutes & Transcript (.docx)",
            data=docx_buf,
            file_name="Live_Meeting_Minutes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key=f"dl_merged_{hash(m.transcript)}",
        )

if __name__ == "__main__":
    render_live_app()
