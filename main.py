from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import cv2
from PIL import Image
import io

app = FastAPI(title="Color Classification API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Color analysis using traditional CV (no TensorFlow)
def analyze_color(image):
    """
    Analyze image for bright/dark classification using computer vision
    Based on brightness and saturation thresholds
    """
    # Convert PIL to OpenCV format
    img_np = np.array(image)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    # Convert to LAB and HSV color spaces
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    # Calculate brightness (L* channel in LAB)
    L = np.mean(lab[:, :, 0]) * (100 / 255)  # Convert to L* scale (0-100)
    
    # Calculate saturation (S channel in HSV)
    S = np.mean(hsv[:, :, 1])
    
    # Calculate colorfulness (standard deviation in RGB)
    R, G, B = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
    rg = np.abs(R - G)
    yb = np.abs(0.5 * (R + G) - B)
    colorfulness = np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg)**2 + np.mean(yb)**2)
    
    # Classification logic (similar to your original app)
    if L > 70:
        color_class = "bright"
        confidence = min(0.95, (L - 70) / 30)  # Scale confidence based on brightness
    elif L < 40:
        color_class = "dark" 
        confidence = min(0.95, (40 - L) / 40)
    else:
        # Middle range - use saturation to decide
        if S > 50:
            color_class = "bright"
            confidence = 0.7
        else:
            color_class = "dark"
            confidence = 0.7
    
    # Boost confidence for very colorful bright items
    if color_class == "bright" and colorfulness > 30:
        confidence = min(0.98, confidence + 0.2)
    
    return color_class, float(confidence), float(L), float(S), float(colorfulness)

# Washing recommendations
def get_washing_recommendation(color_label):
    if color_label == "bright":
        return (
            "✨ **Bright Clothes Care:**\n"
            "- Wash with other bright/pastel colors\n"
            "- Avoid mixing with dark fabrics\n" 
            "- Use cold or warm water (30-40°C)\n"
            "- Turn inside out to preserve colors"
        )
    else:
        return (
            "🌑 **Dark Clothes Care:**\n"
            "- Wash separately or with other dark clothes\n"
            "- Use cold water to prevent fading\n"
            "- Turn inside out before washing\n"
            "- Avoid over-drying"
        )

@app.get("/")
async def root():
    return {"message": "Color Classification API is running!"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "method": "Computer Vision (OpenCV)",
        "available_classes": ["bright", "dark"]
    }

@app.post("/predict")
async def predict_color_type(file: UploadFile = File(...)):
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and validate image
        image_data = await file.read()
        if len(image_data) == 0:
            raise HTTPException(status_code=400, detail="Empty file")
            
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Analyze color using computer vision
        color_class, confidence, brightness, saturation, colorfulness = analyze_color(image)
        
        # Get washing recommendation
        washing_advice = get_washing_recommendation(color_class)
        
        return {
            "color": color_class,
            "confidence": confidence,
            "brightness_L": brightness,
            "saturation": saturation,
            "colorfulness": colorfulness,
            "washing_recommendation": washing_advice,
            "method": "computer_vision"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)