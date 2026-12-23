import io
import time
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
    """Replaces a speaker label (e.g., 'Speaker 1') with an actual name across all fields without calling the API."""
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
    mime_type: str = "audio/wav",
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
        1. {speaker_instruction} Transcribe everything spoken accurately into the 'transcript' field with speaker labels before each turn (e.g., 'Sagar: ...' or 'Speaker 1: ...').
        2. List all identified participants/speakers in the 'participants' field.
        3. Convert the discussion into formal Minutes of Meeting with a title, overview, key decisions, discussion highlights, and all action items.
        For each action item, populate: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
        Use 'TBD' if any field is not mentioned.
        """
    else:
        existing_json = existing_minutes.model_dump_json(indent=2)
        prompt = f"""
        You are updating an ongoing meeting's Minutes of Meeting with a NEW audio recording segment.
        
        EXISTING MINUTES (JSON):
        {existing_json}

        SPEAKER CONTEXT:
        {speaker_instruction}

        INSTRUCTIONS:
        1. Transcribe the NEW audio recording accurately with speaker labels. Append this new transcription chronologically to the existing 'transcript' field (separated by a newline and a '[--- Next Segment ---]' marker).
        2. Update the 'participants' list with any newly identified speakers.
        3. Merge the new discussion into the existing Minutes:
           - Keep or refine the 'meeting_title' and update the 'overview' so it covers the entire meeting so far.
           - Keep all previous 'key_decisions' and 'discussion_highlights', and add any new ones from this segment (avoid duplicates).
           - Keep all previous 'action_items' and append any new action items (or update status/owner/deadline if an existing item was clarified in the new recording).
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
    st.session_state.setdefault("segment_count", 1)
    st.session_state.setdefault("audio_segments", [])
    st.session_state.setdefault("last_pushed_at", None)
    st.session_state.setdefault("auto_push_enabled", True)
    st.session_state.setdefault("speaker_hints", "")

    # Top Control Bar: Interval Settings & Start Fresh Button
    ctrl1, ctrl2, ctrl3 = st.columns([1.5, 1.5, 1])
    with ctrl1:
        interval_sec = st.selectbox(
            "⏱️ Screen Auto-Push Interval",
            [15, 30, 60, 120],
            index=1,
            format_func=lambda x: f"Auto-push every {x} seconds",
        )
    with ctrl2:
        st.session_state["auto_push_enabled"] = st.toggle(
            "Enable Auto-Push to Screen",
            value=st.session_state["auto_push_enabled"],
            help="Automatically refreshes and pushes the latest minutes view on screen at your selected interval.",
        )
    with ctrl3:
        if st.button("🗑️ Start New Meeting (Reset)", use_container_width=True):
            st.session_state["live_minutes"] = None
            st.session_state["live_tokens"] = 0
            st.session_state["segment_count"] = 1
            st.session_state["audio_segments"] = []
            st.session_state["last_pushed_at"] = None
            st.rerun()

    # Speaker / Participant Name Input Box
    st.session_state["speaker_hints"] = st.text_input(
        "👥 Name Speakers / Participants (Optional — helps AI label voices & action owners accurately)",
        value=st.session_state["speaker_hints"],
        placeholder="e.g., Sagar (Lead), Priya (Backend), Rahul (QA)",
    )

    st.divider()

    # Capture Mode Selector
    mode = st.radio(
        "Choose Audio Capture Mode:",
        [
            "🎤 Native Mic Recorder (Built-in Streamlit)",
            "🖥️ System / Speaker + Mic Recorder (Chrome/Edge Tab Share)",
        ],
        horizontal=True,
    )

    existing_m: MeetingMinutes | None = st.session_state.get("live_minutes")
    seg_num = st.session_state["segment_count"]

    if mode == "🎤 Native Mic Recorder (Built-in Streamlit)":
        if existing_m is None:
            st.info(f"**Recording Segment #{seg_num}:** Record your meeting audio below, then click **Generate Initial Minutes**.")
        else:
            st.success(f"**Ready for Segment #{seg_num}:** Record the next part of your meeting below to **merge** into your existing minutes.")

        audio_val = st.audio_input(f"Record Audio (Segment #{seg_num})", key=f"mic_recorder_seg_{seg_num}")

        if audio_val is not None:
            btn_label = (
                "⚡ Generate Initial Minutes"
                if existing_m is None
                else f"➕ Merge Segment #{seg_num} into Existing Minutes"
            )
            if st.button(btn_label, type="primary"):
                with st.spinner("Transcribing speakers and merging into minutes..."):
                    try:
                        raw_bytes = audio_val.getvalue()
                        merged = process_or_merge_audio(
                            raw_bytes,
                            mime_type="audio/wav",
                            existing_minutes=existing_m,
                            speaker_hints=st.session_state["speaker_hints"],
                        )
                        st.session_state["live_minutes"] = merged
                        st.session_state["audio_segments"].append((raw_bytes, "audio/wav"))
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing audio: {e}")

    else:
        st.caption(
            f"Click **Start Recording (Segment #{seg_num})**, pick your **Teams/Zoom tab or Entire Screen**, and check **'Also share system/tab audio'**."
        )
        recorder_html = f"""
        <div style="font-family: sans-serif; padding: 14px; border: 1px solid #444; border-radius: 8px; background: #1e1e1e; color: white;">
            <button id="startBtn" style="padding: 8px 16px; background: #ff4b4b; color: white; border: none; border-radius: 6px; cursor: pointer; font-weight: bold;">
                🔴 Start Speaker + Mic Recording (Segment #{seg_num})
            </button>
            <button id="stopBtn" disabled style="padding: 8px 16px; background: #555; color: white; border: none; border-radius: 6px; cursor: pointer; margin-left: 8px;">
                ⏹️ Stop & Save Segment
            </button>
            <span id="timer" style="margin-left: 14px; font-weight: bold; color: #4da6ff;">00:00</span>
            <p id="status" style="margin-top: 10px; font-size: 14px; color: #ccc;">Status: Ready (Auto-push interval set to {interval_sec}s)</p>
            <a id="downloadLink" style="display:none; color: #4da6ff; font-weight: bold; margin-top: 8px;">📥 Download Recorded Segment (.webm)</a>
        </div>
        <script>
        let mediaRecorder;
        let audioChunks = [];
        let timerInterval;
        let secondsElapsed = 0;
        const pushInterval = {interval_sec};

        function formatTime(sec) {{
            const m = String(Math.floor(sec / 60)).padStart(2, '0');
            const s = String(sec % 60).padStart(2, '0');
            return m + ":" + s;
        }}

        document.getElementById("startBtn").onclick = async () => {{
            try {{
                const displayStream = await navigator.mediaDevices.getDisplayMedia({{ video: true, audio: true }});
                const audioTracks = [...displayStream.getAudioTracks()];

                try {{
                    const micStream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
                    audioTracks.push(...micStream.getAudioTracks());
                }} catch (micErr) {{
                    console.log("No mic found, recording speaker/tab audio only.");
                }}

                if (audioTracks.length === 0) {{
                    document.getElementById("status").innerText = "Error: You must check 'Share tab/system audio' in the popup!";
                    return;
                }}

                const combinedStream = new MediaStream(audioTracks);
                mediaRecorder = new MediaRecorder(combinedStream, {{ mimeType: "audio/webm" }});
                audioChunks = [];
                secondsElapsed = 0;

                mediaRecorder.ondataavailable = e => {{ if (e.data.size > 0) audioChunks.push(e.data); }};
                mediaRecorder.onstop = () => {{
                    clearInterval(timerInterval);
                    const blob = new Blob(audioChunks, {{ type: "audio/webm" }});
                    const url = URL.createObjectURL(blob);
                    const dl = document.getElementById("downloadLink");
                    dl.href = url;
                    dl.download = "meeting_segment_{seg_num}.webm";
                    dl.style.display = "inline-block";
                    document.getElementById("status").innerText = "Status: Segment #{seg_num} saved! Download and upload below to merge into minutes.";
                }};

                mediaRecorder.start(5000);
                document.getElementById("startBtn").disabled = true;
                document.getElementById("stopBtn").disabled = false;
                document.getElementById("status").innerText = "Status: 🎙️ Recording Speaker + Mic Audio...";

                timerInterval = setInterval(() => {{
                    secondsElapsed++;
                    document.getElementById("timer").innerText = formatTime(secondsElapsed);
                    if (secondsElapsed % pushInterval === 0) {{
                        document.getElementById("status").innerText = "⏱️ " + secondsElapsed + "s reached! Click 'Stop & Save Segment' anytime to push & merge minutes to screen.";
                    }}
                }}, 1000);
            }} catch (err) {{
                document.getElementById("status").innerText = "Error: " + err.message;
            }}
        }};

        document.getElementById("stopBtn").onclick = () => {{
            mediaRecorder.stop();
            document.getElementById("startBtn").disabled = false;
            document.getElementById("stopBtn").disabled = true;
        }};
        </script>
        """
        components.html(recorder_html, height=155)

        recorded_file = st.file_uploader(
            f"Upload Recorded Segment #{seg_num} (.webm, .wav, .mp3, .m4a)",
            type=["webm", "wav", "mp3", "m4a"],
            key=f"file_uploader_seg_{seg_num}",
        )
        if recorded_file is not None:
            btn_label = (
                "⚡ Generate Initial Minutes"
                if existing_m is None
                else f"➕ Merge Segment #{seg_num} into Existing Minutes"
            )
            if st.button(btn_label, type="primary"):
                with st.spinner("Transcribing speakers and merging into minutes..."):
                    try:
                        mime_map = {"webm": "audio/webm", "wav": "audio/wav", "mp3": "audio/mp3", "m4a": "audio/mp4"}
                        ext = recorded_file.name.split(".")[-1].lower()
                        mime_type = mime_map.get(ext, "audio/webm")
                        raw_bytes = recorded_file.getvalue()

                        merged = process_or_merge_audio(
                            raw_bytes,
                            mime_type=mime_type,
                            existing_minutes=existing_m,
                            speaker_hints=st.session_state["speaker_hints"],
                        )
                        st.session_state["live_minutes"] = merged
                        st.session_state["audio_segments"].append((raw_bytes, mime_type))
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing audio: {e}")

    # ==========================================================================
    # AUTO-PUSHING LIVE SCREEN DISPLAY
    # ==========================================================================
    run_interval = interval_sec if st.session_state["auto_push_enabled"] else None

    @st.fragment(run_every=run_interval)
    def auto_push_minutes_display():
        m: MeetingMinutes | None = st.session_state.get("live_minutes")
        if not m:
            return

        st.divider()

        # Action Bar: Add New Recording Button + Status Banner
        bar1, bar2 = st.columns([2.2, 1])
        with bar1:
            last_push = st.session_state.get("last_pushed_at") or "Just now"
            total_segs = len(st.session_state.get("audio_segments", []))
            st.success(
                f"✅ **Live Minutes Active** | Segments Merged: **{total_segs}** | "
                f"Last Updated: **{last_push}** | Tokens: **{st.session_state.get('live_tokens', 0):,}**"
            )
        with bar2:
            if st.button("➕ Add New Recording & Merge", type="primary", use_container_width=True):
                st.session_state["segment_count"] += 1
                st.rerun()

        # Quick Speaker Rename Tool (Updates Transcript, Action Owners & Word Doc instantly)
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
                    placeholder="e.g., Sagar",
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
            for idx, (seg_bytes, seg_mime) in enumerate(st.session_state.get("audio_segments", []), start=1):
                st.caption(f"Audio Segment #{idx}")
                st.audio(seg_bytes, format=seg_mime)

            st.text_area(
                "Merged Verbatim Transcript",
                value=m.transcript,
                height=380,
                key=f"transcript_view_{hash(m.transcript)}",
            )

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

        # Full-Width 10-Column Action Items & Download
        st.markdown("### ✅ Action Items (10-Column Tracker)")
        st.dataframe([act.model_dump() for act in m.action_items], use_container_width=True)

        docx_buf = build_docx(m)
        st.download_button(
            label="📥 Download Merged Minutes & Transcript (.docx)",
            data=docx_buf,
            file_name="Merged_Meeting_Minutes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key=f"dl_merged_{hash(m.transcript)}",
        )

    auto_push_minutes_display()

if __name__ == "__main__":
    render_live_app()
