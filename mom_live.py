import io
import json
import time
import base64
from datetime import datetime
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pydantic import BaseModel
from docx import Document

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

    speaker_count = len(minutes.participants)
    if speaker_count > 0:
        out_doc.add_paragraph(
            f"Total Speakers Identified ({speaker_count}): {', '.join(minutes.participants)}"
        )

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

def format_minutes_for_copy(minutes: MeetingMinutes) -> str:
    """Formats the minutes and 10-column action table into clean text for one-click copying."""
    lines = [
        f"# {minutes.meeting_title}",
        f"**Speakers ({len(minutes.participants)}):** {', '.join(minutes.participants) if minutes.participants else 'TBD'}",
        "",
        "## 1. Meeting Overview",
        minutes.overview,
        "",
        "## 2. Key Decisions Made",
    ]
    if minutes.key_decisions:
        lines.extend([f"- {d}" for d in minutes.key_decisions])
    else:
        lines.append("- None recorded")

    lines.append("")
    lines.append("## 3. Discussion Highlights")
    lines.extend([f"- {h}" for h in minutes.discussion_highlights])

    lines.append("")
    lines.append("## 4. Action Items")
    lines.append("| Date | Project | Category | Item | Owner(s) | Status | Version | Priority | Target Date | Remarks |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for a in minutes.action_items:
        lines.append(
            f"| {a.date} | {a.project} | {a.category} | {a.item} | {a.owners} | "
            f"{a.status} | {a.version} | {a.priority} | {a.target_date} | {a.remarks} |"
        )
    return "\n".join(lines)

def apply_bulk_speaker_renames(minutes: MeetingMinutes, rename_map: dict[str, str]) -> MeetingMinutes:
    """Applies all updated speaker names across transcript, summary, action owners, and participant list."""
    updated_transcript = minutes.transcript
    updated_overview = minutes.overview
    updated_decisions = list(minutes.key_decisions)
    updated_highlights = list(minutes.discussion_highlights)
    updated_actions = [ActionItem(**act.model_dump()) for act in minutes.action_items]
    updated_participants = list(minutes.participants)

    for old_label, new_name in rename_map.items():
        old_clean = old_label.strip()
        new_clean = new_name.strip()
        if not old_clean or not new_clean or old_clean == new_clean:
            continue

        updated_transcript = updated_transcript.replace(old_clean, new_clean)
        updated_overview = updated_overview.replace(old_clean, new_clean)
        updated_decisions = [d.replace(old_clean, new_clean) for d in updated_decisions]
        updated_highlights = [h.replace(old_clean, new_clean) for h in updated_highlights]

        for act in updated_actions:
            act.owners = act.owners.replace(old_clean, new_clean)
            act.item = act.item.replace(old_clean, new_clean)
            act.remarks = act.remarks.replace(old_clean, new_clean)

        updated_participants = [
            new_clean if p.strip() == old_clean else p for p in updated_participants
        ]

    # Deduplicate participant names while preserving order
    seen = set()
    deduped_participants = []
    for p in updated_participants:
        if p not in seen:
            seen.add(p)
            deduped_participants.append(p)

    return MeetingMinutes(
        meeting_title=minutes.meeting_title,
        participants=deduped_participants,
        transcript=updated_transcript,
        overview=updated_overview,
        key_decisions=updated_decisions,
        discussion_highlights=updated_highlights,
        action_items=updated_actions,
    )

def call_gemini_with_retry(contents, schema):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash"]
    last_error = None

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": schema,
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

def process_or_merge_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/webm",
    existing_minutes: MeetingMinutes | None = None,
    speaker_hints: str = "",
) -> MeetingMinutes:
    speaker_instruction = (
        f"KNOWN SPEAKERS / PARTICIPANTS IN THIS MEETING: {speaker_hints}. "
        "Use these names whenever you can identify them by voice, context, or when someone addresses them by name. "
        "For any unidentified distinct voices, label them clearly as 'Speaker 1', 'Speaker 2', etc."
        if speaker_hints.strip()
        else "Identify every distinct voice as 'Speaker 1', 'Speaker 2', 'Speaker 3', etc., unless their names are spoken during the conversation."
    )

    if existing_minutes is None:
        prompt = f"""
        Listen carefully to this meeting audio recording and perform these tasks:
        1. {speaker_instruction} Transcribe everything spoken accurately into the 'transcript' field with speaker labels before each turn (e.g., 'Satish: ...' or 'Speaker 1: ...'). If the clip is silent, write '[Silence]'.
        2. Count all distinct voices/speakers heard in the audio and list every single one of them in the 'participants' list (e.g., ['Speaker 1', 'Speaker 2'] or actual names).
        3. Convert the discussion into formal Minutes of Meeting with a title, overview, key decisions, discussion highlights, and all action items.
        For each action item, populate: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
        Use 'TBD' if any field is not mentioned.
        """
    else:
        existing_json = existing_minutes.model_dump_json(indent=2)
        prompt = f"""
        You are updating an ongoing meeting's Minutes of Meeting with a NEW continuous live audio slice.
        
        EXISTING MINUTES (JSON):
        {existing_json}

        SPEAKER CONTEXT:
        {speaker_instruction}

        INSTRUCTIONS:
        1. Transcribe the NEW audio slice accurately with speaker labels. Append this new transcription chronologically to the existing 'transcript' field (separated by a newline). If the new slice is silent, keep the existing transcript unchanged.
        2. Update the 'participants' list so it includes all distinct speakers heard across the meeting so far.
        3. Merge the new discussion into the existing Minutes:
           - Keep or refine the 'meeting_title' and update the 'overview' so it covers the entire meeting so far.
           - Keep all previous 'key_decisions' and 'discussion_highlights', and add any new ones from this slice (avoid duplicates).
           - Keep all previous 'action_items' and append any new action items (or update status/owner/deadline if an existing item was clarified).
        For any missing metadata fields in action items, use 'TBD'.
        """

    return call_gemini_with_retry(
        contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
        schema=MeetingMinutes,
    )

def recheck_and_extract_action_items(current_minutes: MeetingMinutes) -> MeetingMinutes:
    """Re-audits the full transcript and minutes to extract any missed actionable points."""
    existing_json = current_minutes.model_dump_json(indent=2)
    prompt = f"""
    You are a senior executive assistant auditing a meeting transcript and draft Minutes of Meeting to ensure NO actionable points, tasks, follow-ups, or commitments were missed.

    CURRENT MINUTES & FULL TRANSCRIPT (JSON):
    {existing_json}

    INSTRUCTIONS:
    1. Keep the 'transcript' and 'participants' exactly as they are.
    2. Review the entire 'transcript' line-by-line against the current 'action_items', 'key_decisions', and 'discussion_highlights'.
    3. Extract any implicit or explicit tasks, deliverables, reviews, approvals, or follow-ups discussed by any speaker that are missing from 'action_items'.
    4. Refine existing action items so every row has clear, specific descriptions and accurate values for:
       Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
    5. Preserve all valid existing action items and add the newly discovered actionable points. Use 'TBD' only if a detail was truly never mentioned.
    """
    return call_gemini_with_retry(contents=prompt, schema=MeetingMinutes)

def render_live_app():
    st.title("🎙️ Live Meeting Recorder & Auto-Minutes")

    # Initialize session states
    st.session_state.setdefault("live_minutes", None)
    st.session_state.setdefault("live_tokens", 0)
    st.session_state.setdefault("audio_segments", [])
    st.session_state.setdefault("last_pushed_at", None)
    st.session_state.setdefault("processed_chunk_ids", set())
    st.session_state.setdefault("speaker_hints", "")
    st.session_state.setdefault("edit_table_mode", False)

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
            st.session_state["live_audio_bridge"] = ""
            st.session_state["edit_table_mode"] = False
            st.rerun()

    # Speaker / Participant Name Input Box
    st.session_state["speaker_hints"] = st.text_input(
        "👥 Name Speakers / Participants (Optional — helps AI label voices & action owners accurately)",
        value=st.session_state["speaker_hints"],
        placeholder="e.g., Satish (Lead), Priya (Backend), Rahul (QA)",
    )

    # Hidden Streamlit Input Bridge (Receives live base64 audio slices directly from window.parent)
    st.markdown(
        """
        <style>
        div[data-testid="stTextInput"]:has(input[aria-label="LIVE_AUDIO_BRIDGE_INPUT"]) {
            position: absolute;
            left: -9999px;
            height: 0px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    bridge_payload = st.text_input("LIVE_AUDIO_BRIDGE_INPUT", key="live_audio_bridge", label_visibility="collapsed")

    # Inject Continuous Non-Stop Recorder Directly Into Top-Level Page (window.parent)
    capture_speaker_flag = "true" if capture_mode == "🖥️ System / Speaker + Mic" else "false"
    controller_html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; padding: 14px; border: 1px solid #3a3a3a; border-radius: 8px; background: #1e1e1e; color: white;">
        <button id="startBtn" style="padding: 9px 18px; background: #ff4b4b; color: white; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 14px;">
            🔴 Start Non-Stop Live Recording
        </button>
        <button id="stopBtn" disabled style="padding: 9px 18px; background: #444; color: white; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 14px; margin-left: 8px;">
            ⏹️ Stop Recording
        </button>
        <span id="timerBadge" style="display:inline-block; margin-left: 12px; padding: 4px 10px; border-radius: 12px; background: #2b2b2b; color: #4da6ff; font-size: 13px; font-weight: bold;">00:00</span>
        <span id="chunkBadge" style="display:inline-block; margin-left: 8px; padding: 4px 10px; border-radius: 12px; background: #2b2b2b; color: #00d26a; font-size: 13px; font-weight: bold;">Auto-Pushed: 0</span>
        <div id="statusText" style="margin-top: 10px; font-size: 13px; color: #cccccc;">
            Click <b>Start</b> once. Your microphone stays continuously active in this tab—no popups, no stopping—and pushes minutes every <b>{interval_sec}s</b>.
        </div>
    </div>

    <script>
    (function() {{
        const pWin = window.parent;
        const pDoc = pWin.document;
        const intervalMs = {interval_sec} * 1000;
        const captureSpeaker = {capture_speaker_flag};

        if (!pWin.__momRecorder) {{
            pWin.__momRecorder = {{
                active: false,
                stream: null,
                seconds: 0,
                pushed: 0,
                clockTimer: null
            }};
        }}
        const state = pWin.__momRecorder;

        const startBtn = document.getElementById("startBtn");
        const stopBtn = document.getElementById("stopBtn");
        const timerBadge = document.getElementById("timerBadge");
        const chunkBadge = document.getElementById("chunkBadge");
        const statusText = document.getElementById("statusText");

        function updateUI() {{
            const m = String(Math.floor(state.seconds / 60)).padStart(2, "0");
            const s = String(state.seconds % 60).padStart(2, "0");
            timerBadge.innerText = m + ":" + s;
            chunkBadge.innerText = "Auto-Pushed: " + state.pushed;
            if (state.active) {{
                startBtn.disabled = true;
                stopBtn.disabled = false;
                statusText.innerText = "🟢 Recording continuously in background! Auto-pushing every {interval_sec}s without stopping...";
            }} else {{
                startBtn.disabled = false;
                stopBtn.disabled = true;
            }}
        }}
        updateUI();

        function pushToStreamlitInput(chunkId, b64Data) {{
            const inputEl = pDoc.querySelector('input[aria-label="LIVE_AUDIO_BRIDGE_INPUT"]');
            if (!inputEl) return;
            const payload = JSON.stringify({{ id: chunkId, b64: b64Data, mime: "audio/webm" }});
            const nativeSetter = Object.getOwnPropertyDescriptor(pWin.HTMLInputElement.prototype, "value").set;
            nativeSetter.call(inputEl, payload);
            inputEl.dispatchEvent(new Event("input", {{ bubbles: true }}));
            inputEl.dispatchEvent(new KeyboardEvent("keydown", {{ key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true }}));
        }}

        function captureSliceFromLiveStream(stream, durationMs) {{
            return new Promise((resolve) => {{
                const rec = new pWin.MediaRecorder(stream, {{ mimeType: "audio/webm" }});
                const chunks = [];
                rec.ondataavailable = (e) => {{ if (e.data.size > 0) chunks.push(e.data); }};
                rec.onstop = () => {{
                    const blob = new Blob(chunks, {{ type: "audio/webm" }});
                    const reader = new FileReader();
                    reader.onloadend = () => resolve(reader.result);
                    reader.readAsDataURL(blob);
                }};
                rec.start();
                setTimeout(() => {{
                    if (rec.state !== "inactive") rec.stop();
                }}, durationMs);
            }});
        }}

        startBtn.onclick = async () => {{
            try {{
                let tracks = [];
                if (captureSpeaker) {{
                    const disp = await pWin.navigator.mediaDevices.getDisplayMedia({{ video: true, audio: true }});
                    tracks.push(...disp.getAudioTracks());
                    try {{
                        const mic = await pWin.navigator.mediaDevices.getUserMedia({{ audio: true }});
                        tracks.push(...mic.getAudioTracks());
                    }} catch (e) {{}}
                }} else {{
                    const mic = await pWin.navigator.mediaDevices.getUserMedia({{ audio: true }});
                    tracks.push(...mic.getAudioTracks());
                }}

                if (tracks.length === 0) {{
                    statusText.innerText = "Error: No audio track selected. Please allow microphone or check 'Share tab audio'.";
                    return;
                }}

                state.stream = new pWin.MediaStream(tracks);
                state.active = true;
                updateUI();

                if (state.clockTimer) clearInterval(state.clockTimer);
                state.clockTimer = setInterval(() => {{
                    if (!state.active) return;
                    state.seconds++;
                    const m = String(Math.floor(state.seconds / 60)).padStart(2, "0");
                    const s = String(state.seconds % 60).padStart(2, "0");
                    timerBadge.innerText = m + ":" + s;
                }}, 1000);

                while (state.active) {{
                    const dataUrl = await captureSliceFromLiveStream(state.stream, intervalMs);
                    if (dataUrl && dataUrl.includes(",")) {{
                        state.pushed++;
                        chunkBadge.innerText = "Auto-Pushed: " + state.pushed;
                        const b64 = dataUrl.split(",")[1];
                        pushToStreamlitInput(state.pushed + "_" + Date.now(), b64);
                    }}
                }}
            }} catch (err) {{
                statusText.innerText = "Permission / Device Error: " + err.message;
            }}
        }};

        stopBtn.onclick = () => {{
            state.active = false;
            if (state.clockTimer) clearInterval(state.clockTimer);
            if (state.stream) {{
                state.stream.getTracks().forEach(t => t.stop());
                state.stream = null;
            }}
            updateUI();
            statusText.innerText = "⏹️ Recording stopped. All auto-pushed segments are merged below.";
        }};
    }})();
    </script>
    """
    components.html(controller_html, height=110)

    # Process any newly auto-pushed audio slice arriving through the bridge
    if bridge_payload:
        try:
            data = json.loads(bridge_payload)
            cid = data.get("id")
            if cid and cid not in st.session_state["processed_chunk_ids"]:
                st.session_state["processed_chunk_ids"].add(cid)
                raw_bytes = base64.b64decode(data["b64"])
                mime_type = data.get("mime", "audio/webm")

                with st.spinner(f"⚡ Auto-pushing new {interval_sec}s slice into live minutes..."):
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
    # LIVE SCREEN DISPLAY
    # ==========================================================================
    m: MeetingMinutes | None = st.session_state.get("live_minutes")
    if m:
        st.divider()

        # Top Status Metrics Bar (Includes Identified Speaker Count)
        last_push = st.session_state.get("last_pushed_at") or "Just now"
        total_segs = len(st.session_state.get("audio_segments", []))
        speaker_count = len(m.participants)

        stat1, stat2, stat3, stat4 = st.columns(4)
        stat1.metric("👥 Speakers Identified", f"{speaker_count}")
        stat2.metric("🎙️ Audio Slices Merged", f"{total_segs}")
        stat3.metric("⏱️ Last Auto-Push", last_push)
        stat4.metric("🪙 Tokens Consumed", f"{st.session_state.get('live_tokens', 0):,}")

        # Speaker Management & Bulk Rename Panel
        with st.expander(f"👥 Manage & Rename Speakers ({speaker_count} Identified)", expanded=True):
            st.caption("Edit any detected speaker label below and click **Apply Speaker Names** to update the transcript, action owners, and Word export.")
            detected_list = m.participants if m.participants else ["Speaker 1"]
            rename_inputs = {}
            cols = st.columns(min(4, max(1, len(detected_list))))
            for idx, spk in enumerate(detected_list):
                with cols[idx % len(cols)]:
                    rename_inputs[spk] = st.text_input(
                        f"Speaker #{idx + 1} ({spk})",
                        value=spk,
                        key=f"spk_rename_{idx}_{spk}",
                    )
            if st.button("✅ Apply Speaker Names", type="secondary"):
                st.session_state["live_minutes"] = apply_bulk_speaker_renames(m, rename_inputs)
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
            with st.expander(f"🔊 Play Recorded Audio Slices ({total_segs})"):
                for idx, (seg_bytes, seg_mime) in enumerate(st.session_state.get("audio_segments", []), start=1):
                    st.caption(f"Slice #{idx}")
                    st.audio(seg_bytes, format=seg_mime)

        with col_disc:
            st.subheader("📋 What Was Discussed (Merged Minutes)")
            st.markdown(f"### {m.meeting_title}")
            if m.participants:
                st.caption(f"**Participants ({speaker_count}):** {', '.join(m.participants)}")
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

        # One-Click Copy Box (Click the copy icon in top-right of the code block)
        with st.expander("📋 Copy Minutes & Action Items to Clipboard", expanded=False):
            st.caption("Click the **Copy** icon in the top-right corner of the box below to copy all minutes and action items.")
            st.code(format_minutes_for_copy(m), language="markdown")

        st.divider()

        # Action Bar Above the 10-Column Table: Recheck Button + Edit Table Toggle
        st.markdown("### ✅ Action Items (10-Column Tracker)")
        t_btn1, t_btn2, _ = st.columns([1.6, 1.4, 2])

        with t_btn1:
            if st.button("🔍 Recheck Minutes & Extract Actionable Points", type="primary", use_container_width=True):
                with st.spinner("Auditing full transcript and minutes for any missed actionable points..."):
                    try:
                        st.session_state["live_minutes"] = recheck_and_extract_action_items(m)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Recheck error: {e}")

        with t_btn2:
            edit_label = "🔒 Done Editing Table" if st.session_state["edit_table_mode"] else "✏️ Edit Table"
            if st.button(edit_label, use_container_width=True):
                st.session_state["edit_table_mode"] = not st.session_state["edit_table_mode"]
                st.rerun()

        raw_actions = [act.model_dump() for act in m.action_items]

        if st.session_state["edit_table_mode"]:
            st.info("✏️ **Edit Mode Active:** Click any cell to modify text, pick Status/Priority from dropdowns, or add/delete rows below.")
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
        else:
            st.dataframe(raw_actions, use_container_width=True)

        # Convert All (Updated Speakers, Rechecked Minutes, Edited Table & Transcript) to Word (.docx)
        st.divider()
        docx_buf = build_docx(st.session_state["live_minutes"])
        st.download_button(
            label="📄 Convert All & Download Word Document (.docx)",
            data=docx_buf,
            file_name="Final_Meeting_Minutes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary",
            key=f"dl_final_{hash(m.transcript)}_{len(m.action_items)}",
        )

if __name__ == "__main__":
    render_live_app()
