# Customer Support Chatbot

## Project Description
A Customer Support Chatbot developed using Python, Machine Learning, and Streamlit. It understands user queries through intent classification and provides relevant responses.

## Technologies Used
- Python
- Machine Learning
- NLP (Natural Language Processing)
- Streamlit
- Joblib

## How to Run the Project

### Step 1: Open the project folder
Open the project in VS Code.

### Step 2: Activate virtual environment
```powershell
.venv\Scripts\activate
```

### Step 3: Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Train the model (only if needed)
```powershell
python train.py
```

### Step 5: Run the chatbot
```powershell
streamlit run app.py
```

### Step 6: Open in browser
http://localhost:8501

## Important Files
- app.py: Main Streamlit application.
- chatbot.py: Chatbot logic.
- train.py: Model training script.
- intents.json: Intent and response data.
- intent_model.joblib: Saved trained model.
- requirements.txt: Project dependencies.

## Author
Vishujeet Rathore