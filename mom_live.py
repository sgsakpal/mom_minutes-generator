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

def render_live_app():
    st.title("🎙️ Live Meeting Recorder & Auto-Minutes")

    # Initialize session states
    st.session_state.setdefault("live_minutes", None)
    st.session_state.setdefault("live_tokens", 0)
    st.session_state.setdefault("audio_segments", [])
    st.session_state.setdefault("last_pushed_at", None)
    st.session_state.setdefault("processed_chunk_ids", set())
    st.session_state.setdefault("speaker_hints", "")
    st.session_state.setdefault("recorder_session_key", 1)

    # Top Control Bar
    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.8, 1])
    with ctrl1:
        interval_sec = st.selectbox(
            "⏱️ Auto-Push Interval",
            [15, 30, 60, 120],
            index=1,
            format_func=lambda x: f"Every {x} seconds",
        )
    with ctrl2:
        capture_mode = st.radio(
            "Audio Source:",
            ["🎤 Microphone Only", "🖥️ System / Speaker + Mic"],
            horizontal=True,
        )
    with ctrl3:
        st.write("")
        if st.button("🗑️ Start Fresh Meeting", use_container_width=True):
            st.session_state["live_minutes"] = None
            st.session_state["live_tokens"] = 0
            st.session_state["audio_segments"] = []
            st.session_state["last_pushed_at"] = None
            st.session_state["processed_chunk_ids"] = set()
            st.session_state["recorder_session_key"] += 1
            st.rerun()

    # Speaker / Participant Name Input Box
    st.session_state["speaker_hints"] = st.text_input(
        "👥 Name Speakers / Participants (Optional — helps AI label voices & action owners accurately)",
        value=st.session_state["speaker_hints"],
        placeholder="e.g., Satish (Lead), Priya (Backend), Rahul (QA)",
    )

    # Detect actual https:// origin so popup opens on trusted HTTPS domain instead of about:blank
    origin_header = st.context.headers.get("Origin", "")
    if not origin_header:
        host_header = st.context.headers.get("Host", "")
        origin_header = f"https://{host_header}" if host_header else ""

    # Render Bidirectional Auto-Push Launcher
    chunk_payload = live_audio_chunker(
        interval_sec=interval_sec,
        capture_speaker=(capture_mode == "🖥️ System / Speaker + Mic"),
        app_origin=origin_header,
        key=f"auto_chunker_{st.session_state['recorder_session_key']}",
    )

    # Automatically process & merge whenever a new audio chunk arrives from the HTTPS recorder
    if isinstance(chunk_payload, dict) and chunk_payload.get("chunk_id"):
        cid = chunk_payload["chunk_id"]
        if cid not in st.session_state["processed_chunk_ids"]:
            st.session_state["processed_chunk_ids"].add(cid)
            raw_bytes = base64.b64decode(chunk_payload["b64_data"])
            mime_type = chunk_payload.get("mime_type", "audio/webm")

            with st.spinner(f"⏱️ Auto-pushing new {interval_sec}s recording chunk into minutes..."):
                try:
                    merged = process_or_merge_audio(
                        raw_bytes,
                        mime_type=mime_type,
                        existing_minutes=st.session_state["live_minutes"],
                        speaker_hints=st.session_state["speaker_hints"],
                    )
                    st.session_state["live_minutes"] = merged
                    st.session_state["audio_segments"].append((raw_bytes, mime_type))
                except Exception as e:
                    st.error(f"Auto-push error: {e}")

    # ==========================================================================
    # LIVE SCREEN DISPLAY (Updates automatically every time a chunk pushes)
    # ==========================================================================
    m: MeetingMinutes | None = st.session_state.get("live_minutes")
    if m:
        st.divider()

        last_push = st.session_state.get("last_pushed_at") or "Just now"
        total_segs = len(st.session_state.get("audio_segments", []))
        st.success(
            f"✅ **Live Minutes Auto-Updated** | Chunks Merged: **{total_segs}** | "
            f"Last Auto-Push: **{last_push}** | Tokens Consumed: **{st.session_state.get('live_tokens', 0):,}**"
        )

        # Quick Speaker Rename Tool
        with st.expander("✏️ Rename Speakers / Add Participant Names (Instant Update)", expanded=False):
            r1, r2, r3 = st.columns([1.2, 1.2, 0.8])
            with r1:
                detected_options = m.participants if m.participants else ["Speaker 1", "Speaker 2"]
                old_speaker = st.text_input(
                    "Current Speaker Label in Transcript",
                    value=detected_options[0] if detected_options else "Speaker 1",
                    help=f"Detected labels: {', '.join(detected_options)}",
                )
            with r2:
                new_speaker = st.text_input(
                    "Replace With Actual Name",
                    placeholder="e.g., Satish",
                )
            with r3:
                st.write("")
                st.write("")
                if st.button("Apply Name", use_container_width=True):
                    if old_speaker and new_speaker:
                        st.session_state["live_minutes"] = rename_speaker_in_minutes(m, old_speaker, new_speaker)
                        st.rerun()

        # Side-by-Side View: What Was Recorded vs. What Was Discussed
        col_rec, col_disc = st.columns([1, 1.4], gap="large")

        with col_rec:
            st.subheader("🎧 What Was Recorded")
            st.text_area(
                "Live Merged Transcript",
                value=m.transcript,
                height=360,
                key=f"transcript_view_{hash(m.transcript)}",
            )
            with st.expander(f"🔊 Play Individual Recorded Chunks ({total_segs})"):
                for idx, (seg_bytes, seg_mime) in enumerate(st.session_state.get("audio_segments", []), start=1):
                    st.caption(f"Chunk #{idx}")
                    st.audio(seg_bytes, format=seg_mime)

        with col_disc:
            st.subheader("📋 What Was Discussed (Merged Minutes)")
            st.markdown(f"### {m.meeting_title}")
            if m.participants:
                st.caption(f"**Participants / Speakers:** {', '.join(m.participants)}")
            st.markdown(f"**Overview:** {m.overview}")

            st.markdown("**Key Decisions Made**")
            if m.key_decisions:
                for d in m.key_decisions:
                    st.markdown(f"- {d}")
            else:
                st.caption("No formal decisions recorded yet.")

            st.markdown("**Discussion Highlights**")
            for h in m.discussion_highlights:
                st.markdown(f"- {h}")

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

        # Rebuild MeetingMinutes with edited rows so session state & Word export stay in sync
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

def render_standalone_recorder():
    """Renders the recorder on the top-level HTTPS domain so Chrome grants full Mic & Speaker permissions."""
    interval_sec = int(st.query_params.get("interval", 30))
    mode = st.query_params.get("mode", "mic")
    capture_speaker = (mode == "speaker")
    mode_label = "System / Speaker + Mic" if capture_speaker else "Microphone Only"

    st.markdown(f"### 🎙️ Live Recorder — {mode_label} ({interval_sec}s Auto-Push)")

    html_code = f"""
    <div style="font-family: sans-serif; background: #181818; color: #fff; padding: 16px; border-radius: 10px; border: 1px solid #333;">
      <button id="start" style="padding: 10px 18px; background: #ff4b4b; color: white; border: none; border-radius: 6px; font-weight: bold; cursor: pointer;">
        🔴 Start Recording
      </button>
      <button id="stop" disabled style="padding: 10px 18px; background: #444; color: white; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; margin-left: 8px;">
        ⏹️ Stop
      </button>
      <span id="clk" style="margin-left: 12px; font-weight: bold; color: #4da6ff;">00:00</span>
      <p id="msg" style="margin-top: 12px; font-size: 13px; color: #ccc;">
        Click <b>Start Recording</b> and choose <b>Allow</b> when Chrome asks for permissions. Keep this window open during your meeting.
      </p>
    </div>
    <script>
      const bc = new BroadcastChannel("minutes_live_audio_channel");
      let stream = null;
      let active = false;
      let sec = 0;
      let timer = null;
      const intervalMs = {interval_sec} * 1000;
      const captureSpeaker = {"true" if capture_speaker else "false"};

      function recordSlice(s, ms) {{
        return new Promise((resolve) => {{
          const rec = new MediaRecorder(s, {{ mimeType: "audio/webm" }});
          const parts = [];
          rec.ondataavailable = (e) => {{ if (e.data.size > 0) parts.push(e.data); }};
          rec.onstop = () => {{
            const blob = new Blob(parts, {{ type: "audio/webm" }});
            const r = new FileReader();
            r.onloadend = () => resolve(r.result);
            r.readAsDataURL(blob);
          }};
          rec.start();
          setTimeout(() => {{ if (rec.state !== "inactive") rec.stop(); }}, ms);
        }});
      }}

      document.getElementById("start").onclick = async () => {{
        try {{
          let tracks = [];
          if (captureSpeaker) {{
            const disp = await navigator.mediaDevices.getDisplayMedia({{ video: true, audio: true }});
            tracks.push(...disp.getAudioTracks());
            try {{
              const mic = await navigator.mediaDevices.getUserMedia({{ audio: true }});
              tracks.push(...mic.getAudioTracks());
            }} catch (e) {{}}
          }} else {{
            const mic = await navigator.mediaDevices.getUserMedia({{ audio: true }});
            tracks.push(...mic.getAudioTracks());
          }}

          if (tracks.length === 0) {{
            document.getElementById("msg").innerText = "Error: Check 'Share tab/system audio' in the screen share prompt.";
            return;
          }}

          stream = new MediaStream(tracks);
          active = true;
          sec = 0;
          document.getElementById("start").disabled = true;
          document.getElementById("stop").disabled = false;
          document.getElementById("msg").innerText = "🟢 Recording live! Auto-pushing audio every {interval_sec} seconds...";

          timer = setInterval(() => {{
            sec++;
            const m = String(Math.floor(sec / 60)).padStart(2, "0");
            const s = String(sec % 60).padStart(2, "0");
            document.getElementById("clk").innerText = m + ":" + s;
          }}, 1000);

          while (active) {{
            const dataUrl = await recordSlice(stream, intervalMs);
            if (dataUrl && dataUrl.includes(",")) {{
              bc.postMessage({{
                type: "LIVE_AUDIO_CHUNK",
                b64_data: dataUrl.split(",")[1],
                mime_type: "audio/webm"
              }});
            }}
          }}
        }} catch (err) {{
          document.getElementById("msg").innerText = "Error: " + err.message;
        }}
      }};

      document.getElementById("stop").onclick = () => {{
        active = false;
        clearInterval(timer);
        if (stream) stream.getTracks().forEach(t => t.stop());
        document.getElementById("start").disabled = false;
        document.getElementById("stop").disabled = true;
        document.getElementById("msg").innerText = "⏹️ Stopped.";
      }};
    </script>
    """
    components.html(html_code, height=160)

if __name__ == "__main__":
    render_live_app()
