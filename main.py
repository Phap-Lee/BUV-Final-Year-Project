from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import sqlite3
import torch

# Use a global variable for the generator to be initialized during lifespan
generator = None

# Lifespan context manager handles heavy resource loading properly on Windows
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    print("Initializing Fine-Tuned T5-QG Model...")
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        model_name = "valhalla/t5-small-qg-hl"
        
        # Loading objects directly bypasses the "Unknown task" pipeline error
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        print("Success: Model and Tokenizer Objects Ready!")
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
    yield

# Initialize FastAPI with the lifespan manager
app = FastAPI(lifespan=lifespan)

# Allow frontend communication for the Kahoot-style interface
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the SQLite Database
def setup_database():
    conn = sqlite3.connect("quiz_data.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS generated_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            context TEXT,
            question TEXT
        )
    ''')
    conn.commit()
    conn.close()

setup_database()

# Define the expected data format for text input
class ContextInput(BaseModel):
    text: str
    answer: str

@app.post("/generate")
def generate_quiz(data: ContextInput):
    global model, tokenizer
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model objects not initialized")
    
    if data.answer not in data.text:
        raise HTTPException(
            status_code=400, 
            detail="The target answer must be an exact copy-paste match to a phrase in the text."
        )
    
    # Wrap the specific answer inside the paragraph with <hl> tags
    highlighted_context = data.text.replace(data.answer, f"<hl> {data.answer} <hl>", 1)
    
    # Format the final input string
    input_text = f"generate question: {highlighted_context}"
    
    inputs = tokenizer.encode(input_text, return_tensors="pt", padding=True)
    
    try:
        outputs = model.generate(
            inputs, 
            max_length=50,
            num_beams=4,
            early_stopping=True
        )
        generated_q = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Save to database
        conn = sqlite3.connect("quiz_data.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO generated_questions (context, question) VALUES (?, ?)", 
            (data.text, generated_q)
        )
        conn.commit()
        conn.close()
        
        return {"status": "success", "question": generated_q}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
async def get_history():
    # Retrieve the last 5 generated questions for the interface
    conn = sqlite3.connect("quiz_data.db")
    cursor = conn.cursor()
    cursor.execute("SELECT context, question FROM generated_questions ORDER BY id DESC LIMIT 5")
    rows = cursor.fetchall()
    conn.close()
    
    return [{"context": row[0], "question": row[1]} for row in rows]

@app.get("/")
async def root():
    return {"message": "AQG Backend is Running. Use the Frontend to generate quizzes."}

if __name__ == "__main__":
    import uvicorn
    # Running without --reload is more stable for large ML models on Windows
    uvicorn.run(app, host="127.0.0.1", port=8000)