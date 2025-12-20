from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import keras
from PIL import Image
import io
from util import classify

app = FastAPI(title="Pneumonia Classification API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model
model = None
class_names = None

@app.on_event("startup")
async def load_model():
    """Load model when app starts"""
    global model, class_names
    model = keras.models.load_model('./model/pneumonia_classifier.h5')
    with open('./model/labels.txt', 'r') as f:
        class_names = [a[:-1].split(' ')[1] for a in f.readlines()]
    print("✅ Model loaded successfully!")

@app.get("/", response_class=HTMLResponse)
async def home():
    """Main page with embedded HTML"""
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Pneumonia Classification - FastAPI</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                padding: 20px;
            }
            .container {
                background: white;
                padding: 40px;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                max-width: 600px;
                width: 100%;
            }
            h1 { 
                color: #333; 
                text-align: center; 
                margin-bottom: 10px;
                font-size: 28px;
            }
            .subtitle { 
                color: #666; 
                font-size: 14px; 
                text-align: center; 
                margin-bottom: 30px;
            }
            .upload-area {
                border: 3px dashed #667eea;
                border-radius: 15px;
                padding: 60px 20px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                background: #f8f9ff;
                position: relative;
            }
            .upload-area:hover {
                border-color: #764ba2;
                background: #f0f2ff;
                transform: translateY(-2px);
            }
            .upload-area.dragover {
                border-color: #764ba2;
                background: #e8ebff;
                transform: scale(1.02);
                box-shadow: 0 0 20px rgba(102, 126, 234, 0.3);
            }
            .upload-icon {
                font-size: 48px;
                margin-bottom: 20px;
            }
            .upload-text {
                color: #333;
                font-size: 18px;
                margin-bottom: 10px;
                font-weight: 500;
            }
            .upload-hint {
                color: #999;
                font-size: 14px;
            }
            input[type="file"] { display: none; }
            
            #preview { 
                margin: 20px 0; 
                text-align: center;
                display: none;
            }
            #preview img { 
                max-width: 100%; 
                border-radius: 10px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            
            button {
                width: 100%;
                padding: 15px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 16px;
                font-weight: bold;
                cursor: pointer;
                margin-top: 20px;
                transition: all 0.3s ease;
            }
            button:hover:not(:disabled) {
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
            }
            button:disabled { 
                opacity: 0.6; 
                cursor: not-allowed;
                transform: none;
            }
            
            #result {
                margin-top: 20px;
                padding: 25px;
                border-radius: 15px;
                text-align: center;
                display: none;
            }
            #result.normal { 
                background: linear-gradient(135deg, #56ab2f 0%, #a8e063 100%);
                color: white;
            }
            #result.pneumonia { 
                background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
                color: white;
            }
            .result-class {
                font-size: 32px;
                font-weight: bold;
                margin-bottom: 15px;
            }
            .result-confidence {
                font-size: 16px;
                opacity: 0.95;
                margin-bottom: 15px;
            }
            .confidence-bar {
                background: rgba(255, 255, 255, 0.3);
                height: 10px;
                border-radius: 5px;
                overflow: hidden;
                margin-bottom: 10px;
            }
            .confidence-fill {
                background: white;
                height: 100%;
                border-radius: 5px;
                transition: width 0.5s ease;
            }
            
            .loading { 
                display: none; 
                text-align: center; 
                margin: 20px 0;
            }
            .spinner {
                border: 4px solid #f3f3f3;
                border-top: 4px solid #667eea;
                border-radius: 50%;
                width: 40px;
                height: 40px;
                animation: spin 1s linear infinite;
                margin: 0 auto 15px;
            }
            .loading-text {
                color: #667eea;
                font-weight: 500;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            .error {
                background: #ff6b6b;
                color: white;
                padding: 15px;
                border-radius: 10px;
                margin-top: 20px;
                display: none;
                text-align: center;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🫁 Pneumonia Classifier</h1>
            <p class="subtitle">Upload or drag & drop a chest X-ray image</p>
            
            <div class="upload-area" id="uploadArea">
                <div class="upload-icon">📤</div>
                <div class="upload-text">Drag & Drop your image here</div>
                <div class="upload-hint">or click to browse (PNG, JPG, JPEG)</div>
                <input type="file" id="fileInput" accept=".jpeg,.jpg,.png,image/jpeg,image/jpg,image/png">
            </div>
            
            <div id="preview"></div>
            <button id="submitBtn" disabled>Analyze Image</button>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p class="loading-text">Analyzing your image...</p>
            </div>
            
            <div class="error" id="error"></div>
            <div id="result"></div>
        </div>

        <script>
            const uploadArea = document.getElementById('uploadArea');
            const fileInput = document.getElementById('fileInput');
            const preview = document.getElementById('preview');
            const submitBtn = document.getElementById('submitBtn');
            const result = document.getElementById('result');
            const loading = document.getElementById('loading');
            const errorDiv = document.getElementById('error');
            let selectedFile = null;

            // Click to upload
            uploadArea.addEventListener('click', () => fileInput.click());

            // Drag and drop events
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadArea.classList.add('dragover');
            });

            uploadArea.addEventListener('dragleave', (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadArea.classList.remove('dragover');
            });

            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadArea.classList.remove('dragover');
                
                const files = e.dataTransfer.files;
                if (files.length > 0) {
                    handleFile(files[0]);
                }
            });

            // File input change
            fileInput.addEventListener('change', (e) => {
                if (e.target.files.length > 0) {
                    handleFile(e.target.files[0]);
                }
            });

            // Handle file selection
            function handleFile(file) {
                // Validate file type
                const validTypes = ['image/png', 'image/jpeg', 'image/jpg'];
                if (!validTypes.includes(file.type)) {
                    showError('Please upload a valid image file (PNG, JPG, JPEG)');
                    return;
                }

                // Validate file size (16MB max)
                if (file.size > 16 * 1024 * 1024) {
                    showError('File size must be less than 16MB');
                    return;
                }

                selectedFile = file;
                
                // Show preview
                const reader = new FileReader();
                reader.onload = (e) => {
                    preview.innerHTML = `<img src="${e.target.result}">`;
                    preview.style.display = 'block';
                    submitBtn.disabled = false;
                    result.style.display = 'none';
                    errorDiv.style.display = 'none';
                };
                reader.readAsDataURL(file);
            }

            // Submit button click
            submitBtn.addEventListener('click', async () => {
                if (!selectedFile) return;

                const formData = new FormData();
                formData.append('file', selectedFile);

                submitBtn.disabled = true;
                loading.style.display = 'block';
                result.style.display = 'none';
                errorDiv.style.display = 'none';

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await response.json();

                    if (response.ok) {
                        const isPneumonia = data.class_name.toLowerCase() === 'pneumonia';
                        result.className = isPneumonia ? 'pneumonia' : 'normal';
                        result.innerHTML = `
                            <div class="result-class">${data.class_name}</div>
                            <div class="result-confidence">Confidence: ${data.confidence_percent}%</div>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${data.confidence_percent}%"></div>
                            </div>
                        `;
                        result.style.display = 'block';
                    } else {
                        showError(data.detail || 'An error occurred during analysis');
                    }
                } catch (error) {
                    showError('Failed to connect to the server: ' + error.message);
                } finally {
                    loading.style.display = 'none';
                    submitBtn.disabled = false;
                }
            });

            function showError(message) {
                errorDiv.textContent = message;
                errorDiv.style.display = 'block';
                setTimeout(() => {
                    errorDiv.style.display = 'none';
                }, 5000);
            }
        </script>
    </body>
    </html>
    """

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Classify pneumonia from chest X-ray
    
    - **file**: Image file (JPEG, JPG, PNG)
    
    Returns classification result with confidence score
    """
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Classify
        class_name, conf_score = classify(image, model, class_names)
        
        return JSONResponse({
            "class_name": class_name,
            "confidence": float(conf_score),
            "confidence_percent": round(float(conf_score) * 100, 2),
            "filename": file.filename
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Check if API and model are ready"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "classes": class_names
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)