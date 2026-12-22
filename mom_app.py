import io
import os
import streamlit as st
from anthropic import Anthropic
from pydantic import BaseModel
from docx import Document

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

def render_transcript_app():
    st.title("📄 Transcript to Minutes Generator")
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
            with st.spinner("Analyzing transcript with Claude..."):
                try:
                    client = Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
                    
                    prompt = f"""
                    You are an executive assistant. Convert the following meeting transcript into formal Minutes of Meeting.
                    Extract key decisions, discussion highlights, and all action items.
                    For each action item, extract or infer appropriate values for: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
                    If any metadata fields are not mentioned, populate with 'TBD' or logical defaults.

                    Transcript:
                    {transcript_text}
                    """

                    response = client.messages.parse(
                        model="claude-haiku-4-5",
                        max_tokens=4096,
                        messages=[{"role": "user", "content": prompt}],
                        output_format=MeetingMinutes,
                    )
                    minutes: MeetingMinutes = response.parsed_output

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

                    in_tokens = response.usage.input_tokens
                    out_tokens = response.usage.output_tokens
                    total_tokens = in_tokens + out_tokens
                    est_usd = (in_tokens / 1_000_000 * 1.00) + (out_tokens / 1_000_000 * 5.00)

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Input Tokens", f"{in_tokens:,}")
                    c2.metric("Output Tokens", f"{out_tokens:,}")
                    c3.metric("Total Consumed", f"{total_tokens:,}")
                    c4.metric("Est. Cost (USD)", f"${est_usd:.4f}")

                    st.download_button(
                        label="📥 Download Generated_Meeting_Minutes.docx",
                        data=buffer,
                        file_name="Generated_Meeting_Minutes.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )
                except Exception as e:
                    st.error(f"Error generating minutes: {e}")

if __name__ == "__main__":
    render_transcript_app()
