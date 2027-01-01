from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pathlib import Path

BASE = Path(__file__).resolve().parent
prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)

NAVY = RGBColor(25, 40, 75)
BLUE = RGBColor(45, 105, 180)
WHITE = RGBColor(255, 255, 255)
GRAY = RGBColor(85, 95, 110)


def add_slide(title, points=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Background
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = WHITE

    # Header
    header = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0,
        prs.slide_width, Inches(1.15)
    )
    header.fill.solid()
    header.fill.fore_color.rgb = NAVY
    header.line.fill.background()

    box = slide.shapes.add_textbox(
        Inches(0.55), Inches(0.25), Inches(12), Inches(0.7)
    )
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if points:
        body = slide.shapes.add_textbox(
            Inches(0.85), Inches(1.55), Inches(11.7), Inches(5.3)
        )
        tf = body.text_frame
        tf.word_wrap = True

        for i, point in enumerate(points):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = point
            p.font.size = Pt(21)
            p.font.color.rgb = GRAY
            p.space_after = Pt(19)

    return slide


# 1. Title
slide = prs.slides.add_slide(prs.slide_layouts[6])
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = NAVY

box = slide.shapes.add_textbox(
    Inches(1), Inches(2.1), Inches(11.3), Inches(2)
)
tf = box.text_frame
p = tf.paragraphs[0]
p.text = "ML CONCEPT TUTOR"
p.font.size = Pt( forty := 40)
p.font.bold = True
p.font.color.rgb = WHITE
p.alignment = PP_ALIGN.CENTER

p = tf.add_paragraph()
p.text = "An AI-powered learning and concept diagnosis platform"
p.font.size = Pt(23)
p.font.color.rgb = WHITE
p.alignment = PP_ALIGN.CENTER

# 2. Problem and objective
add_slide("Problem & Project Objective", [
    "Learners can struggle to understand machine learning concepts and identify misconceptions.",
    "The ML Concept Tutor aims to provide structured, AI-assisted explanations and learning support.",
    "It combines multimodal diagnosis, transformer models, retrieval-augmented generation and fine-tuning.",
    "The platform is designed around separate services and role-based access."
])

# 3. Architecture
slide = add_slide("System Architecture")
image_path = BASE / "architecture.png"
if image_path.exists():
    slide.shapes.add_picture(
        str(image_path), Inches(1.0), Inches(1.35),
        width=Inches(11.3), height=Inches(5.8)
    )
else:
    add_slide("Architecture diagram not found", [
        "Expected file: docs/architecture.png"
    ])

# 4. Modules
add_slide("Four Core Modules", [
    "Module 1 – Multimodal diagnosis: text, audio, video and ML plot inputs.",
    "Module 2 – Transformer models: classification, question generation and summarisation.",
    "Module 3 – RAG: retrieve relevant learning material and provide source-grounded answers.",
    "Module 4 – Fine-tuning: adapt an open-source model using ML question-answer data."
])

# 5. RAG workflow
add_slide("Module 3 – RAG Workflow", [
    "1. Collect learning material such as notes, textbooks and solved examples.",
    "2. Clean documents and split them into smaller chunks.",
    "3. Generate embeddings and store chunks in ChromaDB.",
    "4. Retrieve the top 5 relevant chunks for a learner's question.",
    "5. Use retrieved context to support an answer and its source citations.",
    "Evaluation fixture: 20 ML concept questions. Actual retrieval and faithfulness scores require a connected RAG pipeline."
])

# 6. Security
add_slide("Authentication & Security", [
    "JWT-based authentication protects service endpoints.",
    "Three roles: Learner, Faculty and Admin.",
    "Password storage uses secure password hashing.",
    "Access tokens and refresh tokens support authenticated sessions.",
    "Learner progress should be isolated by learner identity.",
    "Internal services communicate through the ml_tutor_internal network."
])

# 7. Evaluation
add_slide("Model & Retrieval Evaluation", [
    "Module 2: report training loss, validation loss and task metrics.",
    "Generation: compare temperature, top-k and top-p sampling.",
    "Module 3: evaluate retrieval hit rate and answer faithfulness using at least 20 questions.",
    "Module 4: compare base and fine-tuned models on at least 20 held-out examples.",
    "Report measured results only after the evaluation pipelines have been run."
])

# 8. Demo flow
add_slide("Proposed Demo Flow", [
    "1. Open the React web application.",
    "2. Log in and demonstrate learner, faculty and admin roles.",
    "3. Navigate through Modules 1–4.",
    "4. Submit a sample ML concept question.",
    "5. Show the retrieved chunks and source citations in Module 3.",
    "6. Demonstrate evaluation reports and service health checks."
])

output = BASE / "ML_Tutor_Demo.pptx"
prs.save(output)
print(f"Presentation created: {output}")
print(f"Total slides: {len(prs.slides)}")
