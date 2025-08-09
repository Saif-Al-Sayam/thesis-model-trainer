import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import Dataset
import torch

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'models'
ALLOWED_EXTENSIONS = {'csv', 'json', 'txt'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function to check file extensions
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load base model
base_model_name = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process the file based on extension
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filename.endswith('.json'):
            df = pd.read_json(filepath)
        else:
            with open(filepath, 'r') as f:
                text = f.read()
            df = pd.DataFrame({'text': [text]})
        
        # Convert to dataset format
        dataset = Dataset.from_pandas(df)
        
        # Tokenize the dataset
        def tokenize_function(examples):
            return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)
        
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        
        # Save the processed dataset
        processed_path = os.path.join(app.config['UPLOAD_FOLDER'], f"processed_{filename}")
        tokenized_dataset.save_to_disk(processed_path)
        
        return jsonify({
            'message': 'File successfully uploaded and processed',
            'filename': filename,
            'processed_path': processed_path
        })
    
    return jsonify({'error': 'File type not allowed'}), 400

@app.route('/train', methods=['POST'])
def train_model():
    data = request.json
    processed_path = data.get('processed_path')
    model_name = data.get('model_name', 'custom_chatbot')
    
    if not processed_path or not os.path.exists(processed_path):
        return jsonify({'error': 'Invalid dataset path'}), 400
    
    # Load the processed dataset
    dataset = Dataset.load_from_disk(processed_path)
    
    # Initialize model
    model = AutoModelForCausalLM.from_pretrained(base_model_name)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=os.path.join(MODEL_FOLDER, model_name),
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        save_steps=10_000,
        save_total_limit=2,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )
    
    # Train
    trainer.train()
    
    # Save model
    model_path = os.path.join(MODEL_FOLDER, model_name)
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    
    return jsonify({
        'message': 'Model training completed',
        'model_path': model_path
    })

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    model_path = data.get('model_path')
    message = data.get('message')
    
    if not model_path or not os.path.exists(model_path):
        return jsonify({'error': 'Model not found'}), 404
    
    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Generate response
    input_ids = tokenizer.encode(message + tokenizer.eos_token, return_tensors='pt')
    output = model.generate(
        input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.9
    )
    
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    
    return jsonify({
        'response': response.replace(message, '').strip()
    })

if __name__ == '__main__':
    app.run(debug=True)