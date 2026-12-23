import io
import wave
import threading
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from google import genai
from google.genai import types
from pydantic import BaseModel
from docx import Document

# 1. Define 10-Column Action Item Structure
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

    buf = io.BytesIO()
    out_doc.save(buf)
    buf.seek(0)
    return buf

# 2. Thread-Safe Audio Buffer Class (Safe across WebRTC background threads)
class AudioBufferManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.buffer = bytearray()

    def append(self, data: bytes):
        with self.lock:
            self.buffer.extend(data)

    def clear(self):
        with self.lock:
            self.buffer = bytearray()

    def get_wav_bytes(self) -> bytes:
        with self.lock:
            pcm_data = bytes(self.buffer)
        if not pcm_data:
            return b""
        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(48000)
            wf.writeframes(pcm_data)
        return wav_io.getvalue()

def get_buffer_manager() -> AudioBufferManager:
    if "audio_manager" not in st.session_state:
        st.session_state["audio_manager"] = AudioBufferManager()
    return st.session_state["audio_manager"]

# 3. Render Function
def render_live_app():
    st.title("🎙️ Live Meeting Recorder & Auto-Minutes")
    st.caption(
        "Click **START** to record from your microphone (or Virtual Audio Cable for speaker + mic). "
        "Minutes automatically generate and refresh on screen at your chosen interval."
    )

    audio_mgr = get_buffer_manager()
    st.session_state.setdefault("live_minutes", None)
    st.session_state.setdefault("live_tokens", 0)

    # Bind callback directly to this session's AudioBufferManager instance
    def audio_frame_callback(frame):
        audio_mgr.append(frame.to_ndarray().tobytes())
        return frame

    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        webrtc_ctx = webrtc_streamer(
            key="live-meeting-audio",
            mode=WebRtcMode.SENDONLY,
            audio_frame_callback=audio_frame_callback,
            media_stream_constraints={"video": False, "audio": True},
            rtc_configuration={"iceServers": [{"urls": ["stun:google.com"]}]},
        )
    with col_ctrl2:
        interval_sec = st.selectbox(
            "Screen Auto-Update Interval",
            [30, 60, 120],
            index=0,
            format_func=lambda x: f"Every {x} seconds"
        )
        if st.button("🗑️ Clear Recording & Reset"):
            audio_mgr.clear()
            st.session_state["live_minutes"] = None
            st.session_state["live_tokens"] = 0
            st.rerun()

    # Auto-refreshing fragment on your chosen interval
    @st.fragment(run_every=interval_sec)
    def live_minutes_updater():
        wav_bytes = audio_mgr.get_wav_bytes()
        # Process if recording is active and buffer has > ~5 seconds of audio
        if webrtc_ctx.state.playing and len(wav_bytes) > 480000:
            with st.spinner("Updating live minutes from recorded audio..."):
                try:
                    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
                    prompt = """
                    Listen to this ongoing meeting recording and generate up-to-date formal Minutes of Meeting.
                    Extract key decisions, discussion highlights, and all action items.
                    For each action item, populate: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
                    Use 'TBD' if any field is not mentioned.
                    """
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=[
                            prompt,
                            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                        ],
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": MeetingMinutes,
                        },
                    )
                    st.session_state["live_minutes"] = response.parsed
                    if response.usage_metadata:
                        st.session_state["live_tokens"] += (response.usage_metadata.total_token_count or 0)
                except Exception as e:
                    st.warning(f"Interval update skipped: {e}")

        # Display latest minutes on screen
        m: MeetingMinutes | None = st.session_state.get("live_minutes")
        if m:
            st.success(f"Live Minutes Updated (Cumulative Session Tokens: {st.session_state.get('live_tokens', 0):,})")
            st.markdown(f"### {m.meeting_title}")
            st.markdown(f"**Overview:** {m.overview}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Key Decisions Made**")
                for d in m.key_decisions:
                    st.markdown(f"- {d}")
            with c2:
                st.markdown("**Discussion Highlights**")
                for h in m.discussion_highlights:
                    st.markdown(f"- {h}")

            st.markdown("**Action Items (10-Column Tracker)**")
            st.dataframe([act.model_dump() for act in m.action_items], use_container_width=True)

            docx_buf = build_docx(m)
            st.download_button(
                label="📥 Download Current Minutes (.docx)",
                data=docx_buf,
                file_name="Live_Meeting_Minutes.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                key="live_dl_btn"
            )
        elif webrtc_ctx.state.playing:
            st.info(f"🎙️ Recording active... First draft of minutes will appear after {interval_sec} seconds.")

    live_minutes_updater()

if __name__ == "__main__":
    render_live_app()
