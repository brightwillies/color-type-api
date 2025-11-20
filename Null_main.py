from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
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

# Model variables
model = None
IMG_SIZE = 224

# Color classes (EXACTLY from your app)
CLASS_INDICES = {'bright': 0, 'dark': 2}  
IDX_TO_CLASS = {0: "bright", 2: "dark"}



@app.on_event("startup")
async def load_model():
    global model
    
    try:
        print("🔄 Starting model load...")
        
        # Load model - EXACTLY like your app
        MODEL_PATH = "effnet_b0_color_classifier_v2.h5"
        
        # Check if model file exists
        import os
        if not os.path.exists(MODEL_PATH):
            print(f"❌ Model file not found: {MODEL_PATH}")
            print(f"📁 Current directory: {os.getcwd()}")
            print(f"📁 Files in directory: {os.listdir('.')}")
            return
        
        print(f"✅ Model file found: {MODEL_PATH}")
        print("🔄 Loading TensorFlow model...")
        
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        
        print("✅ Color Model loaded successfully!")
        print("📊 Available classes: bright, dark")
        
        # Test prediction with dummy data
        print("🧪 Testing model with dummy input...")
        dummy_input = np.random.random((1, 224, 224, 3)).astype(np.float32)
        dummy_input = tf.keras.applications.efficientnet.preprocess_input(dummy_input)
        test_output = model.predict(dummy_input, verbose=0)
        print(f"✅ Model test passed! Output shape: {test_output.shape}")
        
    except Exception as e:
        print(f"❌ Error loading color model: {e}")
        import traceback
        traceback.print_exc()
        raise e
    

@app.get("/")
async def root():
    return {"message": "Color Classification API is running!"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if model else "error",
        "model_loaded": model is not None,
        "available_classes": ["bright", "dark"]
    }

# ============================
#   IMAGE PREPROCESSING (EXACTLY from your app)
# ============================
def preprocess_image(img):
    img = img.convert("RGB")
    img_np = np.array(img)
    resized = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))
    batch = np.expand_dims(resized, axis=0)
    batch = tf.keras.applications.efficientnet.preprocess_input(batch)
    return batch, img_np

def predict_color(img):
    batch, rgb = preprocess_image(img)
    preds = model.predict(batch, verbose=0)[0]

    # Extract only bright (0) and dark (2) predictions - EXACTLY like your app
    bright_score = preds[0]
    dark_score = preds[2]

    if bright_score >= dark_score:
        return "bright", rgb, bright_score
    else:
        return "dark", rgb, dark_score

# ============================
#   LAUNDRY ADVICE (EXACTLY from your app)
# ============================
def get_washing_recommendation(color_label):
    if color_label == "bright":
        return (
            "✨ **Bright Clothes**\n"
            "- Wash with other bright/pastel colors.\n"
            "- Avoid mixing with dark fabrics.\n"
            "- Use cold or warm water."
        )
    else:
        return (
            "🌑 **Dark Clothes**\n"
            "- Wash separately or with other dark clothes.\n"
            "- Use cold water to prevent fading."
        )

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
        
        # Predict - EXACTLY like your app
        pred_class, rgb, confidence = predict_color(image)
        
        # ---------- Brightness & Saturation Override (EXACTLY from your app) ----------
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)

        L = np.mean(lab[:, :, 0]) * (100 / 255)  # convert brightness to L*
        S = np.mean(hsv[:, :, 1])

        # Override using physics-based rules - EXACTLY like your app
        override = pred_class
        if L > 70:
            override = "bright"
        elif L < 40:
            override = "dark"
        else:
            override = pred_class  # fallback to model decision

        final_color = override
        
        # Get washing recommendation
        washing_advice = get_washing_recommendation(final_color)
        
        # Get all probabilities
        batch, _ = preprocess_image(image)
        all_preds = model.predict(batch, verbose=0)[0]
        bright_prob = float(all_preds[0])
        dark_prob = float(all_preds[2])
        
        return {
            "color": final_color,
            "confidence": float(confidence),
            "brightness_L": float(L),
            "saturation": float(S),
            "washing_recommendation": washing_advice,
            "probabilities": {
                "bright": bright_prob,
                "dark": dark_prob
            },
            "used_brightness_override": final_color != pred_class
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)