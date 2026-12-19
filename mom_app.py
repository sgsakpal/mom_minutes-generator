!pip install -q gradio

import json
import os
import gradio as gr
import google.generativeai as genai
import docx
from docx import Document
from google.colab import userdata

# Securely load your API key within the backend code
API_KEY = userdata.get('GEMINI_API_KEY')
genai.configure(api_key=API_KEY)

def generate_minutes(file_obj):
    if not file_obj:
        return "Error: Please upload a transcript file.", None
    
    # Read file content
    filename = file_obj.name
    _, file_extension = os.path.splitext(filename)
    
    try:
        if file_extension.lower() == '.docx':
            doc = docx.Document(filename)
            transcript_text = '\n'.join([para.text for para in doc.paragraphs])
        else:
            with open(filename, "r", encoding="utf-8") as f:
                transcript_text = f.read()
    except Exception as e:
        return f"Error reading file: {e}", None
        
    # Auto-detect best active model
    target_model = "models/gemini-3.5-flash-lite"
    try:
        available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        preferred_candidates = [
            "models/gemini-3.5-flash-lite",
            "models/gemini-3.5-flash",
            "models/gemini-3.6-flash",
            "models/gemini-3.7-flash",
            "models/gemini-3.8-flash",
            "models/gemini-flash-latest"
        ]
        for candidate in preferred_candidates:
            if candidate in available_models:
                target_model = candidate
                break
    except:
        pass

    # Prepare generation structure
    prompt = f"""
    You are an executive assistant. Convert the following meeting transcript into formal Minutes of Meeting.
    Extract key decisions, discussion highlights, and all action items.
    For each action item, extract or infer appropriate values for: Date, Project, Category, Item, Owner(s), Status, Version, Priority, Target Date, and Remarks.
    If any metadata fields are not mentioned, populate with 'TBD' or logical defaults.

    Transcript:
    {transcript_text}
    """

    try:
        model = genai.GenerativeModel(
            model_name=target_model,
            generation_config={
                "response_mime_type": "application/json",
                "response_schema": {
                    "type": "OBJECT",
                    "properties": {
                        "meeting_title": {"type": "STRING"},
                        "overview": {"type": "STRING"},
                        "key_decisions": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "discussion_highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "action_items": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "date": {"type": "STRING"},
                                    "project": {"type": "STRING"},
                                    "category": {"type": "STRING"},
                                    "item": {"type": "STRING"},
                                    "owners": {"type": "STRING"},
                                    "status": {"type": "STRING"},
                                    "version": {"type": "STRING"},
                                    "priority": {"type": "STRING"},
                                    "target_date": {"type": "STRING"},
                                    "remarks": {"type": "STRING"}
                                },
                                "required": [
                                    "date", "project", "category", "item", "owners", 
                                    "status", "version", "priority", "target_date", "remarks"
                                ]
                            }
                        }
                    },
                    "required": ["meeting_title", "overview", "key_decisions", "discussion_highlights", "action_items"]
                }
            }
        )
        
        response = model.generate_content(prompt)
        minutes = json.loads(response.text)
    except Exception as e:
        return f"Error during AI processing: {e}", None

    # Generate document
    try:
        out_doc = Document()
        out_doc.add_heading(minutes["meeting_title"], level=0)
        out_doc.add_heading("1. Meeting Overview", level=1)
        out_doc.add_paragraph(minutes["overview"])
        
        out_doc.add_heading("2. Key Decisions Made", level=1)
        for d in minutes["key_decisions"]:
            out_doc.add_paragraph(d, style="List Bullet")
            
        out_doc.add_heading("3. Discussion Highlights", level=1)
        for h in minutes["discussion_highlights"]:
            out_doc.add_paragraph(h, style="List Bullet")
            
        out_doc.add_heading("4. Action Items", level=1)
        headers = ["Date", "Project", "Category", "Item", "Owner(s)", "Status", "Version", "Priority", "Target Date", "Remarks"]
        table = out_doc.add_table(rows=1, cols=10)
        table.style = "Table Grid"
        hdr_cells = table.rows[0].cells
        for idx, h_name in enumerate(headers):
            hdr_cells[idx].text = h_name
            
        for act in minutes["action_items"]:
            row_cells = table.add_row().cells
            row_cells[0].text = act.get("date", "TBD")
            row_cells[1].text = act.get("project", "TBD")
            row_cells[2].text = act.get("category", "TBD")
            row_cells[3].text = act.get("item", "TBD")
            row_cells[4].text = act.get("owners", "TBD")
            row_cells[5].text = act.get("status", "TBD")
            row_cells[6].text = act.get("version", "TBD")
            row_cells[7].text = act.get("priority", "TBD")
            row_cells[8].text = act.get("target_date", "TBD")
            row_cells[9].text = act.get("remarks", "TBD")
            
        output_filepath = "Generated_Meeting_Minutes.docx"
        out_doc.save(output_filepath)
        return "Minutes generated successfully! Download your file below.", output_filepath
    except Exception as e:
        return f"Error compiling document: {e}", None

# Create Web UI with only transcript input
iface = gr.Interface(
    fn=generate_minutes,
    inputs=[
        gr.File(label="Upload Transcript (.docx or .txt)", file_types=[".docx", ".txt"])
    ],
    outputs=[
        gr.Textbox(label="Status Message"),
        gr.File(label="Download Minutes (.docx)")
    ],
    title="Meeting Minutes Generator",
    description="Upload a meeting transcript to automatically generate professional meeting minutes structured in Word format with action items.",
    theme="soft"
)

# Launch with share=True to generate a public link
iface.launch(share=True, debug=True)
