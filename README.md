# Backend — Placement Prediction + Interview Prep + Resume Rating API

Same FastAPI app as the original project, extended with two new AI-powered endpoints.
Everything the ML predictor needs (models/*.pkl) is unchanged.

## New endpoints

### `POST /interview-prep`
```json
{
  "role": "Software Engineer",
  "domain": "Backend Development",
  "experience_level": "Fresher",
  "resume_text": "optional, tailors questions to the resume",
  "num_questions": 6
}
```
Returns generated questions with `why_asked` and `answer_tips`, plus `general_tips`.

### `POST /resume-rating`
```json
{
  "resume_text": "full resume text, min 50 chars",
  "target_role": "Software Engineer (optional)"
}
```
Returns `overall_score`, `category_scores`, `strengths`, `weaknesses`, `suggestions`.

Both endpoints call Google's Gemini API server-side (never expose the API key in the Flutter app).

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Set your Gemini API key (get one free at https://aistudio.google.com/apikey):

```bash
export GEMINI_API_KEY="your-key-here"     # Windows (PowerShell): $env:GEMINI_API_KEY="your-key-here"
# optional, defaults to gemini-2.0-flash:
export GEMINI_MODEL="gemini-2.0-flash"
```

Run locally:

```bash
uvicorn api.app:app --reload
```

Visit `http://localhost:8000/docs` for interactive Swagger docs of all 5 endpoints
(`/health`, `/predict`, `/model-info`, `/interview-prep`, `/resume-rating`).

## Deploying to Vercel

Same as before (`vercel --prod`), just also add the env var in the Vercel dashboard:
**Project → Settings → Environment Variables → `GEMINI_API_KEY`**.

## Without a Gemini key

`/predict` and `/model-info` keep working with zero setup (pure sklearn, no external calls).
`/interview-prep` and `/resume-rating` will return a `503` with a clear message until the key is set.
