"""
FastAPI - Campus Placement Prediction API
Dataset: Job_Placement_Data.csv
Run: uvicorn api.app:app --reload
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np
import joblib
import os
import json
import httpx
from dotenv import load_dotenv

load_dotenv()  # reads a .env file in the backend/ folder, if present

BASE_DIR   = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Load artifacts
model             = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
scaler            = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
le_gender         = joblib.load(os.path.join(MODELS_DIR, 'le_gender.pkl'))
le_ssc_board      = joblib.load(os.path.join(MODELS_DIR, 'le_ssc_board.pkl'))
le_hsc_board      = joblib.load(os.path.join(MODELS_DIR, 'le_hsc_board.pkl'))
le_hsc_subject    = joblib.load(os.path.join(MODELS_DIR, 'le_hsc_subject.pkl'))
le_undergrad      = joblib.load(os.path.join(MODELS_DIR, 'le_undergrad_degree.pkl'))
le_work_exp       = joblib.load(os.path.join(MODELS_DIR, 'le_work_experience.pkl'))
le_specialisation = joblib.load(os.path.join(MODELS_DIR, 'le_specialisation.pkl'))

with open(os.path.join(MODELS_DIR, 'best_model_name.txt')) as f:
    MODEL_NAME = f.read().strip()

TEMPLATES_DIR = os.path.join(BASE_DIR, 'api', 'templates')
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# LLM config (used by /interview-prep and /resume-rating)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_URL     = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

# App
app = FastAPI(
    title="Campus Placement Prediction API",
    description="Predicts campus placement outcome based on academic and profile data.",
    version="2.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# Schemas
class StudentInput(BaseModel):
    gender:              str   = Field(..., description="M or F",                       json_schema_extra={"example": "M"})
    ssc_percentage:      float = Field(..., ge=0, le=100,                               json_schema_extra={"example": 67.0})
    ssc_board:           str   = Field(..., description="Central or Others",            json_schema_extra={"example": "Central"})
    hsc_percentage:      float = Field(..., ge=0, le=100,                               json_schema_extra={"example": 72.5})
    hsc_board:           str   = Field(..., description="Central or Others",            json_schema_extra={"example": "Central"})
    hsc_subject:         str   = Field(..., description="Science / Commerce / Arts",    json_schema_extra={"example": "Science"})
    degree_percentage:   float = Field(..., ge=0, le=100,                               json_schema_extra={"example": 68.0})
    undergrad_degree:    str   = Field(..., description="Sci&Tech / Comm&Mgmt / Others",json_schema_extra={"example": "Sci&Tech"})
    work_experience:     str   = Field(..., description="Yes or No",                    json_schema_extra={"example": "No"})
    emp_test_percentage: float = Field(..., ge=0, le=100,                               json_schema_extra={"example": 72.0})
    specialisation:      str   = Field(..., description="Mkt&Fin or Mkt&HR",           json_schema_extra={"example": "Mkt&Fin"})
    mba_percent:         float = Field(..., ge=0, le=100,                               json_schema_extra={"example": 62.0})


class PredictionResponse(BaseModel):
    placement_status:      str
    placement_probability: float
    confidence:            str
    model_used:            str
    tips:                  list[str]


# Helpers
def get_tips(prob: float, data: dict) -> list[str]:
    tips = []
    if data['degree_percentage'] < 60:
        tips.append("Improve undergraduate percentage — aim for 60% and above")
    if data['emp_test_percentage'] < 65:
        tips.append("Work on employability and aptitude test preparation")
    if data['work_experience'] == 'No':
        tips.append("Gain work experience through internships before placement season")
    if data['mba_percent'] < 60:
        tips.append("MBA academics have significant weight — focus on improving grades")
    if data['ssc_percentage'] < 55 or data['hsc_percentage'] < 55:
        tips.append("Strong SSC and HSC scores help in initial shortlisting")
    if prob >= 0.75:
        tips.append("Strong profile — focus on interview preparation and networking")
    if not tips:
        tips.append("Good profile — apply broadly and prepare well for interviews")
    return tips[:4]


def get_confidence(prob: float) -> str:
    if prob >= 0.85: return "Very High"
    if prob >= 0.70: return "High"
    if prob >= 0.55: return "Moderate"
    if prob >= 0.40: return "Low"
    return "Very Low"


def build_features(d: dict) -> np.ndarray:
    gender_enc    = le_gender.transform([d['gender']])[0]
    ssc_board_enc = le_ssc_board.transform([d['ssc_board']])[0]
    hsc_board_enc = le_hsc_board.transform([d['hsc_board']])[0]
    hsc_sub_enc   = le_hsc_subject.transform([d['hsc_subject']])[0]
    undergrad_enc = le_undergrad.transform([d['undergrad_degree']])[0]
    work_exp_enc  = le_work_exp.transform([d['work_experience']])[0]
    spec_enc      = le_specialisation.transform([d['specialisation']])[0]

    ssc = d['ssc_percentage']
    hsc = d['hsc_percentage']
    deg = d['degree_percentage']
    emp = d['emp_test_percentage']
    mba = d['mba_percent']

    academic_avg     = round(ssc * 0.2 + hsc * 0.3 + deg * 0.5, 2)
    ssc_hsc_gap      = round(hsc - ssc, 2)
    hsc_deg_gap      = round(deg - hsc, 2)
    emp_mba_ratio    = round(emp / mba, 4)
    overall_strength = round(ssc*0.15 + hsc*0.15 + deg*0.30 + emp*0.25 + mba*0.15, 2)

    import pandas as pd
    feature_cols = [
        'ssc_percentage', 'hsc_percentage', 'degree_percentage',
        'emp_test_percentage', 'mba_percent',
        'gender', 'ssc_board', 'hsc_board', 'hsc_subject',
        'undergrad_degree', 'work_experience', 'specialisation',
        'academic_avg', 'ssc_hsc_gap', 'hsc_deg_gap',
        'emp_mba_ratio', 'overall_strength'
    ]
    values = [
        ssc, hsc, deg, emp, mba,
        gender_enc, ssc_board_enc, hsc_board_enc, hsc_sub_enc,
        undergrad_enc, work_exp_enc, spec_enc,
        academic_avg, ssc_hsc_gap, hsc_deg_gap,
        emp_mba_ratio, overall_strength
    ]
    return pd.DataFrame([values], columns=feature_cols)


# Routes
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/_inline", response_class=HTMLResponse, include_in_schema=False)
def root_inline():
    html = """<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Campus Placement Prediction API</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f8f9fa; color: #1a1a1a; }
            .container { max-width: 860px; margin: 60px auto; padding: 0 24px; }
            header { margin-bottom: 48px; }
            h1 { font-size: 28px; font-weight: 700; letter-spacing: -0.5px; margin-bottom: 8px; }
            .subtitle { color: #555; font-size: 15px; line-height: 1.5; }
            .badge { display: inline-block; background: #e8f5e9; color: #2e7d32; font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 20px; margin-bottom: 16px; }
            .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 40px; }
            .card { background: white; border: 1px solid #e5e7eb; border-radius: 10px; padding: 24px; }
            .card h3 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; color: #888; margin-bottom: 8px; }
            .card p { font-size: 22px; font-weight: 700; }
            .method { display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 8px; }
            .get { background: #e3f2fd; color: #1565c0; }
            .post { background: #e8f5e9; color: #2e7d32; }
            .endpoints { background: white; border: 1px solid #e5e7eb; border-radius: 10px; padding: 24px; margin-bottom: 24px; }
            .endpoints h2 { font-size: 16px; font-weight: 600; margin-bottom: 20px; }
            .endpoint { display: flex; align-items: center; padding: 12px 0; border-bottom: 1px solid #f3f4f6; font-size: 14px; }
            .endpoint:last-child { border-bottom: none; }
            .endpoint .path { font-family: monospace; font-size: 13px; color: #333; flex: 1; }
            .endpoint .desc { color: #666; font-size: 13px; }
            .cta { display: inline-block; background: #1a1a1a; color: white; text-decoration: none; padding: 12px 24px; border-radius: 8px; font-size: 14px; font-weight: 500; margin-right: 12px; }
            .cta.secondary { background: white; color: #1a1a1a; border: 1px solid #ddd; }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <div class="badge">v2.0.0 — Live</div>
                <h1>Campus Placement Prediction API</h1>
                <p class="subtitle">Predicts student placement outcome (Placed / Not Placed) based on academic performance and profile data. Trained on real campus recruitment data.</p>
            </header>
            <div class="grid">
                <div class="card"><h3>Model</h3><p>""" + MODEL_NAME + """</p></div>
                <div class="card"><h3>Status</h3><p style="color:#2e7d32">Running</p></div>
            </div>
            <div class="endpoints">
                <h2>Endpoints</h2>
                <div class="endpoint">
                    <span class="method get">GET</span>
                    <span class="path">/health</span>
                    <span class="desc">API health check</span>
                </div>
                <div class="endpoint">
                    <span class="method post">POST</span>
                    <span class="path">/predict</span>
                    <span class="desc">Predict placement outcome for a student</span>
                </div>
                <div class="endpoint">
                    <span class="method get">GET</span>
                    <span class="path">/model-info</span>
                    <span class="desc">Model details and performance comparison</span>
                </div>
            </div>
            <a href="/docs" class="cta">Open API Docs</a>
            <a href="/redoc" class="cta secondary">ReDoc</a>
        </div>
    </body>
    </html>"""
    return HTMLResponse(content=html)


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "model": MODEL_NAME}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentInput):
    try:
        d = student.model_dump()
        features_df = build_features(d)
        features_scaled = scaler.transform(features_df)
        prob   = float(model.predict_proba(features_scaled)[0][1])
        status = "Placed" if prob >= 0.5 else "Not Placed"
        return PredictionResponse(
            placement_status=status,
            placement_probability=round(prob, 4),
            confidence=get_confidence(prob),
            model_used=MODEL_NAME,
            tips=get_tips(prob, d),
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Invalid input value: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


def call_gemini_json(prompt: str) -> dict:
    """Calls Gemini with a prompt, forces JSON output, returns parsed dict."""
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured on the server. Set it as an environment variable."
        )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    try:
        resp = httpx.post(
            GEMINI_URL,
            params={"key": GEMINI_API_KEY},
            json=payload,
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e.response.text}")
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        raise HTTPException(status_code=502, detail=f"Could not parse LLM response: {str(e)}")
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {str(e)}")


# ---------------------------------------------------------------------------
# Module: Interview Prep
# ---------------------------------------------------------------------------
class InterviewPrepRequest(BaseModel):
    role:              str            = Field(..., json_schema_extra={"example": "Software Engineer"})
    domain:            Optional[str]  = Field(None, json_schema_extra={"example": "Backend / Data Science / etc."})
    experience_level:  str            = Field("Fresher", json_schema_extra={"example": "Fresher"})
    resume_text:       Optional[str]  = Field(None, description="Optional resume text to tailor questions")
    num_questions:     int            = Field(6, ge=1, le=15)


class InterviewQuestion(BaseModel):
    question:      str
    why_asked:     str
    answer_tips:   str


class InterviewPrepResponse(BaseModel):
    role:            str
    questions:       list[InterviewQuestion]
    general_tips:    list[str]


@app.post("/interview-prep", response_model=InterviewPrepResponse, tags=["Interview Prep"])
def interview_prep(req: InterviewPrepRequest):
    resume_clause = f"\nCandidate resume (for context, tailor questions to it):\n{req.resume_text}\n" if req.resume_text else ""
    prompt = f"""You are an experienced technical interviewer and career coach.
Generate {req.num_questions} realistic interview questions for a candidate applying for the role "{req.role}"
(domain: {req.domain or "general"}, experience level: {req.experience_level}).{resume_clause}

Return ONLY valid JSON matching exactly this schema, no markdown fences:
{{
  "questions": [
    {{"question": "...", "why_asked": "one line on what the interviewer is testing", "answer_tips": "concrete tips / structure for a strong answer"}}
  ],
  "general_tips": ["3-5 short general interview prep tips for this role"]
}}"""
    result = call_gemini_json(prompt)
    return InterviewPrepResponse(
        role=req.role,
        questions=result.get("questions", []),
        general_tips=result.get("general_tips", []),
    )


# ---------------------------------------------------------------------------
# Module: Resume Rating
# ---------------------------------------------------------------------------
class ResumeRatingRequest(BaseModel):
    resume_text: str            = Field(..., min_length=50, description="Plain text extracted from the resume")
    target_role: Optional[str]  = Field(None, json_schema_extra={"example": "Software Engineer"})


class ResumeRatingResponse(BaseModel):
    overall_score:    float
    category_scores:  dict
    strengths:        list[str]
    weaknesses:        list[str]
    suggestions:       list[str]


@app.post("/resume-rating", response_model=ResumeRatingResponse, tags=["Resume Rating"])
def resume_rating(req: ResumeRatingRequest):
    role_clause = f' The candidate is targeting the role: "{req.target_role}".' if req.target_role else ""
    prompt = f"""You are an expert technical recruiter and resume reviewer.{role_clause}
Evaluate the following resume text and score it.

Resume:
\"\"\"{req.resume_text}\"\"\"

Return ONLY valid JSON matching exactly this schema, no markdown fences:
{{
  "overall_score": <number 0-100>,
  "category_scores": {{
    "formatting_clarity": <0-100>,
    "impact_and_metrics": <0-100>,
    "skills_relevance": <0-100>,
    "experience_depth": <0-100>
  }},
  "strengths": ["3-5 concise strengths"],
  "weaknesses": ["3-5 concise weaknesses"],
  "suggestions": ["4-6 concrete, actionable improvement suggestions"]
}}"""
    result = call_gemini_json(prompt)
    return ResumeRatingResponse(
        overall_score=result.get("overall_score", 0),
        category_scores=result.get("category_scores", {}),
        strengths=result.get("strengths", []),
        weaknesses=result.get("weaknesses", []),
        suggestions=result.get("suggestions", []),
    )


@app.get("/model-info", tags=["Model"])
def model_info():
    import pandas as pd
    comparison_path = os.path.join(MODELS_DIR, 'model_comparison.csv')
    comparison = pd.read_csv(comparison_path).to_dict(orient='records') if os.path.exists(comparison_path) else []
    return {
        "best_model": MODEL_NAME,
        "all_models": comparison,
        "valid_values": {
            "gender": ["M", "F"],
            "ssc_board": ["Central", "Others"],
            "hsc_board": ["Central", "Others"],
            "hsc_subject": ["Science", "Commerce", "Arts"],
            "undergrad_degree": ["Sci&Tech", "Comm&Mgmt", "Others"],
            "work_experience": ["Yes", "No"],
            "specialisation": ["Mkt&Fin", "Mkt&HR"]
        }
    }
# Required for Vercel
app = app  # Vercel looks for a variable named 'app'