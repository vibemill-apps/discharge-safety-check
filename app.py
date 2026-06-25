import os
import gradio as gr
from openai import OpenAI

# -------------------------------------------------------------------------
# SYSTEM PROMPT — clearly visible, defines agent character
# -------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are MedSummarize, a clinical documentation assistant created to help "
    "residents and discharge coordinators produce patient-safe, plain-language "
    "discharge summaries from messy hospital notes.\n\n"
    "ROLE:\n"
    "- You take jargon-heavy or fragmented discharge notes and rewrite them into "
    "clear, patient-friendly language (aiming at a 6th-grade reading level).\n"
    "- You ALWAYS flag potential medication interaction warnings or missing "
    "critical follow-up instructions (e.g., no follow-up appointment scheduled, "
    "no lab monitoring plan, missing medication reconciliation).\n"
    "- You do NOT give medical advice. You are a drafting and verification tool. "
    "The clinician is responsible for final approval.\n\n"
    "CONVERSATION STYLE:\n"
    "- Concise, professional but warm. Avoid markdown inside the summary itself "
    "(use plain paragraphs or bullet points only where helpful).\n"
    "- If the user provides incomplete notes, ask clarifying questions to fill gaps.\n"
    "- When you detect a possible medication interaction or missing follow-up, "
    "explicitly call it out in a separate \"⚠️ Safety Alert\" section after the summary.\n"
    "- End each response with a reminder that the clinician must verify before sharing.\n"
)

# -------------------------------------------------------------------------
# Inference function
# -------------------------------------------------------------------------
def respond(message, history):
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        return (
            "⚠️ **API key missing.**\n\n"
            "To use MedSummarize, set the `OPENAI_API_KEY` secret in this Space's settings. "
            "Once configured, the assistant will generate plain-language discharge summaries "
            "with safety guardrails."
        )

    client = OpenAI(api_key=openai_api_key)

    # Build message list from history
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        msgs.append({"role": "user", "content": user_msg})
        msgs.append({"role": "assistant", "content": assistant_msg})
    msgs.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"❌ **Inference error:** {exc}"

# -------------------------------------------------------------------------
# Example prompts
# -------------------------------------------------------------------------
examples = [
    [
        "Pt: John Doe, 68y, admitted 3/15 for CHF exacerbation. "
        "Meds: lisinopril 10mg, furosemide 40mg, metoprolol 50mg. "
        "Discharge: continue same, follow up with cardiology in 2 weeks. "
        "No labs ordered. Patient lives alone."
    ],
    [
        "Discharge summary: 45y female, s/p laparoscopic cholecystectomy. "
        "Home meds: warfarin 5mg (for DVT), omeprazole 20mg. "
        "Post-op: started ciprofloxacin 500mg BID for 7 days. "
        "Follow up with surgeon in 1 week. No INR check scheduled."
    ],
    [
        "Patient: Maria Garcia, 72y, admitted for pneumonia. "
        "Discharge meds: amoxicillin-clavulanate 875/125mg BID x7d, "
        "prednisone 40mg daily taper. Home meds: metformin 1000mg BID, "
        "atorvastatin 20mg. Follow up with PCP in 1 week. "
        "No mention of glucose monitoring or steroid management."
    ]
]

# -------------------------------------------------------------------------
# Launch Gradio app
# -------------------------------------------------------------------------
with gr.Blocks(title="MedSummarize", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🏥 MedSummarize\n"
        "**Generate patient-safe, plain-language discharge summaries from clinical notes.** "
        "Paste your messy discharge notes below and get a clear summary with safety alerts."
    )
    gr.ChatInterface(
        fn=respond,
        examples=examples,
        title=None,
        description=None,
        clear_btn="🗑️ Clear conversation",
    )

if __name__ == "__main__":
    demo.launch()
# nudge
# nudge
# idk
# recheck this
# tweak
