import io
import os
import hmac
import streamlit as st
from google import genai
from pydantic import BaseModel
from docx import Document

# 1. Streamlit Page Setup
st.set_page_config(page_title="Meeting Minutes Generator", page_icon="📝", layout="wide")

# 2. Password Authentication Gate
def check_password():
    if st.session_state.get("password_correct", False):
        return True

    st.title("🔒 Protected App")
    password_input = st.text_input("Enter password to access the Minutes Generator", type="password")

    if st.button("Login", type="primary"):
        if hmac.compare_digest(password_input, st.secrets["APP_PASSWORD"]):
            st.session_state["password_correct"] = True
            st.rerun()
        else:
            st.error("Incorrect password. Please try again.")
    return False

if not check_password():
    st.stop()

# 3. Define your 10-column Action Item structure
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

# 4. Main App UI
st.title("📝 Meeting Minutes Generator")
st.write("Upload a meeting transcript (.docx, .txt, or .vtt) to generate structured Word minutes with a 10-column action item tracker.")

uploaded_file = st.file_uploader("Upload Transcript", type=["docx", "txt", "vtt"])

if uploaded_file is not None:
    _, file_extension = os.path.splitext(uploaded_file.name)
    
    if file_extension.lower() == ".docx":
        input_doc = Document(uploaded_file)
        transcript_text = "\n".join([para.text for para in input_doc.paragraphs])
    else:
        transcript_text = uploaded_file.read().decode("utf-8")

    if st.button("Generate Minutes", type="primary"):
        with st.spinner("Analyzing transcript and extracting action items..."):
            try:
                client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
                
                prompt = f"""
                You are an executive assistant. Convert the following meeting transcript into formal Minutes of Meeting.
                Extract key decisions, discussion highlights, and all action items.
                For each action item, extract or infer appropriate values for: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
                If any metadata fields are not mentioned, populate with 'TBD' or logical defaults.

                Transcript:
                {transcript_text}
                """

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": MeetingMinutes,
                    },
                )
                minutes: MeetingMinutes = response.parsed

                # 5. Build Word Document in memory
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
                hdr_cells = table.rows[0].cells
                for idx, h_name in enumerate(headers):
                    hdr_cells[idx].text = h_name

                for act in minutes.action_items:
                    row_cells = table.add_row().cells
                    row_cells[0].text = act.date
                    row_cells[1].text = act.project
                    row_cells[2].text = act.category
                    row_cells[3].text = act.item
                    row_cells[4].text = act.owners
                    row_cells[5].text = act.status
                    row_cells[6].text = act.version
                    row_cells[7].text = act.priority
                    row_cells[8].text = act.target_date
                    row_cells[9].text = act.remarks

                buffer = io.BytesIO()
                out_doc.save(buffer)
                buffer.seek(0)

                st.success("Minutes generated successfully!")
                st.download_button(
                    label="📥 Download Generated_Meeting_Minutes.docx",
                    data=buffer,
                    file_name="Generated_Meeting_Minutes.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                )
            except Exception as e:
                st.error(f"Error generating minutes: {e}")
