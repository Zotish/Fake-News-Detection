## Backend Run

### Create venv
python -m venv .venv

### Activate (mac/linux)
source .venv/bin/activate

### Activate (windows)
.venv\Scripts\activate

### Install
pip install -r requirements.txt

### Run
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

### Test
GET  http://localhost:8000/health
POST http://localhost:8000/predict
Body: {"text":"some news text..."}
