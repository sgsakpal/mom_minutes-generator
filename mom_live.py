import io
import time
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
    transcript: str
    overview: str
    key_decisions: list[str]
    discussion_highlights: list[str]
    action_items: list[ActionItem]

def build_docx(minutes: MeetingMinutes) -> io.BytesIO:
    out_doc = Document()
    out_doc.add_heading(minutes.meeting_title, level=0)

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

def process_audio_with_gemini(audio_bytes: bytes, mime_type: str = "audio/wav") -> MeetingMinutes:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = """
    Listen carefully to this meeting audio recording and perform two tasks:
    1. Transcribe everything spoken in the recording accurately into the 'transcript' field (identify speakers as Speaker 1, Speaker 2, etc., if multiple voices are heard).
    2. Convert the discussion into formal Minutes of Meeting with a title, overview, key decisions, discussion highlights, and all action items.
    For each action item, populate: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
    Use 'TBD' if any field is not mentioned.
    """

    # Auto-retry with fallback if 503 high demand occurs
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
    st.session_state.setdefault("live_minutes", None)
    st.session_state.setdefault("live_tokens", 0)
    st.session_state.setdefault("last_audio_bytes", None)
    st.session_state.setdefault("last_audio_mime", "audio/wav")

    mode = st.radio(
        "Choose Audio Capture Mode:",
        [
            "🎤 Native Mic Recorder (Built-in Streamlit)",
            "🖥️ System / Speaker + Mic Recorder (Chrome/Edge Tab Share)",
        ],
        horizontal=True,
    )

    if mode == "🎤 Native Mic Recorder (Built-in Streamlit)":
        st.caption("Record directly from your microphone. Click Stop when done to see what was recorded and generate minutes.")
        audio_val = st.audio_input("Record Meeting Audio")

        if audio_val is not None:
            if st.button("⚡ Generate Minutes & Transcript", type="primary"):
                with st.spinner("Transcribing recording and analyzing discussion..."):
                    try:
                        raw_bytes = audio_val.getvalue()
                        st.session_state["last_audio_bytes"] = raw_bytes
                        st.session_state["last_audio_mime"] = "audio/wav"
                        st.session_state["live_minutes"] = process_audio_with_gemini(raw_bytes, mime_type="audio/wav")
                    except Exception as e:
                        st.error(f"Error processing audio: {e}")

    else:
        st.caption(
            "Click **Start Speaker + Mic Recording**, pick your **Teams/Zoom tab or Entire Screen**, and check **'Also share system/tab audio'**."
        )
        recorder_html = """
        <div style="font-family: sans-serif; padding: 12px; border: 1px solid #444; border-radius: 8px; background: #1e1e1e; color: white;">
            <button id="startBtn" style="padding: 8px 16px; background: #ff4b4b; color: white; border: none; border-radius: 6px; cursor: pointer; font-weight: bold;">
                🔴 Start Speaker + Mic Recording
            </button>
            <button id="stopBtn" disabled style="padding: 8px 16px; background: #555; color: white; border: none; border-radius: 6px; cursor: pointer; margin-left: 8px;">
                ⏹️ Stop & Prepare Download
            </button>
            <p id="status" style="margin-top: 10px; font-size: 14px; color: #ccc;">Status: Ready</p>
            <a id="downloadLink" style="display:none; color: #4da6ff; font-weight: bold; margin-top: 8px;">📥 Download Recorded Audio (.webm)</a>
        </div>
        <script>
        let mediaRecorder;
        let audioChunks = [];

        document.getElementById("startBtn").onclick = async () => {
            try {
                const displayStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
                const audioTracks = [...displayStream.getAudioTracks()];

                try {
                    const micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    audioTracks.push(...micStream.getAudioTracks());
                } catch (micErr) {
                    console.log("No mic found, recording speaker/tab audio only.");
                }

                if (audioTracks.length === 0) {
                    document.getElementById("status").innerText = "Error: You must check 'Share tab/system audio' in the popup!";
                    return;
                }

                const combinedStream = new MediaStream(audioTracks);
                mediaRecorder = new MediaRecorder(combinedStream, { mimeType: "audio/webm" });
                audioChunks = [];

                mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
                mediaRecorder.onstop = () => {
                    const blob = new Blob(audioChunks, { type: "audio/webm" });
                    const url = URL.createObjectURL(blob);
                    const dl = document.getElementById("downloadLink");
                    dl.href = url;
                    dl.download = "meeting_recording.webm";
                    dl.style.display = "inline-block";
                    document.getElementById("status").innerText = "Status: Recording stopped! Download the .webm file below and drop it into the uploader.";
                };

                mediaRecorder.start(5000);
                document.getElementById("startBtn").disabled = true;
                document.getElementById("stopBtn").disabled = false;
                document.getElementById("status").innerText = "Status: 🎙️ Recording Speaker + Mic Audio...";
            } catch (err) {
                document.getElementById("status").innerText = "Error: " + err.message;
            }
        };

        document.getElementById("stopBtn").onclick = () => {
            mediaRecorder.stop();
            document.getElementById("startBtn").disabled = false;
            document.getElementById("stopBtn").disabled = true;
        };
        </script>
        """
        components.html(recorder_html, height=145)

        recorded_file = st.file_uploader("Upload Recorded Audio (.webm, .wav, .mp3, .m4a)", type=["webm", "wav", "mp3", "m4a"])
        if recorded_file is not None:
            if st.button("⚡ Generate Minutes & Transcript", type="primary"):
                with st.spinner("Transcribing recording and analyzing discussion..."):
                    try:
                        mime_map = {"webm": "audio/webm", "wav": "audio/wav", "mp3": "audio/mp3", "m4a": "audio/mp4"}
                        ext = recorded_file.name.split(".")[-1].lower()
                        mime_type = mime_map.get(ext, "audio/webm")
                        raw_bytes = recorded_file.getvalue()

                        st.session_state["last_audio_bytes"] = raw_bytes
                        st.session_state["last_audio_mime"] = mime_type
                        st.session_state["live_minutes"] = process_audio_with_gemini(raw_bytes, mime_type=mime_type)
                    except Exception as e:
                        st.error(f"Error processing audio: {e}")

    # ==========================================================================
    # DISPLAY ON SCREEN: WHAT WAS RECORDED vs. WHAT WAS DISCUSSED
    # ==========================================================================
    m: MeetingMinutes | None = st.session_state.get("live_minutes")
    if m:
        st.divider()
        st.success(f"Analysis Complete! (Tokens Consumed: {st.session_state.get('live_tokens', 0):,})")

        col_rec, col_disc = st.columns([1, 1.4], gap="large")

        # LEFT COLUMN: What Was Recorded (Audio Player + Word-for-Word Transcript)
        with col_rec:
            st.subheader("🎧 What Was Recorded")
            if st.session_state.get("last_audio_bytes"):
                st.audio(
                    st.session_state["last_audio_bytes"],
                    format=st.session_state.get("last_audio_mime", "audio/wav"),
                )
            st.text_area(
                "Verbatim Recorded Transcript",
                value=m.transcript,
                height=380,
                help="Exact word-for-word transcription of what the AI heard in your recording.",
            )

        # RIGHT COLUMN: What Was Discussed (Structured Minutes & Action Items)
        with col_disc:
            st.subheader("📋 What Was Discussed (Minutes)")
            st.markdown(f"### {m.meeting_title}")
            st.markdown(f"**Overview:** {m.overview}")

            st.markdown("**Key Decisions Made**")
            if m.key_decisions:
                for d in m.key_decisions:
                    st.markdown(f"- {d}")
            else:
                st.caption("No formal decisions recorded.")

            st.markdown("**Discussion Highlights**")
            for h in m.discussion_highlights:
                st.markdown(f"- {h}")

        # FULL-WIDTH BOTTOM: 10-Column Action Items & Word Download
        st.markdown("### ✅ Action Items (10-Column Tracker)")
        st.dataframe([act.model_dump() for act in m.action_items], use_container_width=True)

        docx_buf = build_docx(m)
        st.download_button(
            label="📥 Download Full Minutes & Transcript (.docx)",
            data=docx_buf,
            file_name="Live_Meeting_Minutes.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

if __name__ == "__main__":
    render_live_app()
