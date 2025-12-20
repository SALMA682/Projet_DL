from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import keras
from PIL import Image
import io
import os

# Import classify function
# Make sure util.py is in the pneumonia app directory
from .util import classify

# Load model once when Django starts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'pneumonia', 'model', 'pneumonia_classifier.h5')
LABELS_PATH = os.path.join(BASE_DIR, 'pneumonia', 'model', 'labels.txt')

model = keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, 'r') as f:
    class_names = [a[:-1].split(' ')[1] for a in f.readlines()]

def index(request):
    """Main page with upload form"""
    return render(request, 'pneumonia/index.html')

@csrf_exempt  # Disable CSRF for API endpoint (use with caution!)
@require_http_methods(["POST"])
def predict(request):
    """API endpoint for pneumonia classification"""
    
    if 'file' not in request.FILES:
        return JsonResponse({'error': 'No file uploaded'}, status=400)
    
    file = request.FILES['file']
    
    # Validate file type
    allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
    if file.content_type not in allowed_types:
        return JsonResponse({'error': 'Invalid file type. Use JPEG or PNG'}, status=400)
    
    try:
        # Read and process image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Classify
        class_name, conf_score = classify(image, model, class_names)
        
        return JsonResponse({
            'class_name': class_name,
            'confidence': float(conf_score),
            'confidence_percent': round(float(conf_score) * 100, 2),
            'filename': file.name
        })
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)