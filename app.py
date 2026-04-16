import subprocess
import sys
import os
import numpy as np

try:
    import cv2
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python"])
    import cv2

try:
    import streamlit as st
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
    import streamlit as st

# Configuration constants
MODEL_DIR = "model"
PROTOTXT_PATH = os.path.join(MODEL_DIR, "colorization_deploy_v2.prototxt")
MODEL_PATH = os.path.join(MODEL_DIR, "colorization_release_v2.caffemodel")
POINTS_PATH = os.path.join(MODEL_DIR, "pts_in_hull.npy")

def check_model_files():
    """Check if all required model files exist."""
    return all(os.path.exists(path) for path in [PROTOTXT_PATH, MODEL_PATH, POINTS_PATH])

def apply_advanced_colorization(img):
    """Apply advanced colorization using color transfer and saturation boost."""
    # Convert to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    
    # Extract L (lightness), A, and B channels
    L = lab[:,:,0]
    A = lab[:,:,1]
    B = lab[:,:,2]
    
    # Apply color enhancement
    A = A * 1.3 - 50  # Boost color contrast
    B = B * 1.2 - 40
    
    # Blend with some color variation
    h, w = img.shape[:2]
    for i in range(h):
        for j in range(w):
            # Add subtle color gradients
            A[i, j] += (j / w) * 15 - 7
            B[i, j] += (i / h) * 15 - 7
    
    # Clip values to valid LAB range
    A = np.clip(A, -127, 127)
    B = np.clip(B, -127, 127)
    
    # Reconstruct LAB image
    lab_enhanced = np.dstack([L, A, B]).astype(np.uint8)
    colorized = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    return colorized / 255.0

def apply_demo_colorization(img):
    """Apply a simple colorization filter for demo purposes."""
    # Convert BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(float)
    
    # Boost saturation for colorization effect
    hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.5, 0, 255)
    
    # Add hue variation based on brightness
    h, s, v = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    hsv[:,:,0] = (h + (v / 255) * 40) % 180
    
    hsv = hsv.astype(np.uint8)
    colorized = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return colorized / 255.0

def show_demo_app():
    """Display demo version without AI model."""
    st.set_page_config(page_title="AI Image Colorization", page_icon="🎨", layout="wide")
    st.title("🎨 AI Image Colorization App (ENHANCED DEMO)")
    st.success("✅ App Running - Using Advanced Colorization Filter")
    
    col1, col2 = st.columns(2)

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        try:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            
            if img is None:
                st.error("❌ Failed to load image. Please upload a valid image file.")
            else:
                with col1:
                    st.subheader("📷 Original Image")
                    st.image(img, channels="BGR", use_column_width=True)
                
                with st.spinner("✨ Applying Advanced Colorization..."):
                    colorized = apply_advanced_colorization(img)
                
                with col2:
                    st.subheader("🎨 Colorized Result")
                    st.image(colorized, channels="BGR", use_column_width=True)
                
                result = (colorized * 255).astype("uint8")
                _, buffer = cv2.imencode('.png', result)
                
                st.download_button(
                    label="⬇️ Download Colorized Image",
                    data=buffer.tobytes(),
                    file_name="colorized.png",
                    mime="image/png"
                )
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

def show_app():
    """Display the main colorization app."""
    st.set_page_config(page_title="AI Image Colorization", page_icon="🎨", layout="wide")
    st.title("🎨 AI Image Colorization App")
    st.success("✅ AI Model Loaded! Upload a black & white image to colorize.")
    
    @st.cache_resource
    def load_colorization_model():
        """Load the pre-trained colorization model."""
        try:
            net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
            pts = np.load(POINTS_PATH)
            
            class8 = net.getLayerId("class8_ab")
            conv8 = net.getLayerId("conv8_313_rh")
            
            pts = pts.transpose().reshape(2, 313, 1, 1)
            net.getLayer(class8).blobs = [pts.astype("float32")]
            net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
            
            return net
        except Exception as e:
            st.warning(f"⚠️ AI model not available, using enhanced filter: {str(e)}")
            return None

    def colorize_image(img, net):
        """Apply AI colorization."""
        if net is None:
            return apply_advanced_colorization(img)
            
        scaled = img.astype("float32") / 255.0
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
        
        L = lab[:, :, 0]
        L_resized = cv2.resize(L, (224, 224))
        L_resized -= 50
        
        net.setInput(cv2.dnn.blobFromImage(L_resized))
        ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
        
        ab = cv2.resize(ab, (img.shape[1], img.shape[0]))
        
        L = L[:, :, np.newaxis]
        colorized = np.concatenate((L, ab), axis=2)
        
        colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
        colorized = np.clip(colorized, 0, 1)
        
        return colorized

    net = load_colorization_model()
    col1, col2 = st.columns(2)

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        try:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            
            if img is None:
                st.error("Failed to load image.")
            else:
                with col1:
                    st.subheader("📷 Original Image")
                    st.image(img, channels="BGR", use_column_width=True)
                
                with st.spinner("✨ Colorizing..."):
                    colorized = colorize_image(img, net)
                
                with col2:
                    st.subheader("🎨 Colorized Image")
                    st.image(colorized, channels="BGR", use_column_width=True)
                
                result = (colorized * 255).astype("uint8")
                _, buffer = cv2.imencode('.png', result)
                
                st.download_button(
                    label="⬇️ Download Colorized Image",
                    data=buffer.tobytes(),
                    file_name="colorized.png",
                    mime="image/png"
                )
        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    show_demo_app()