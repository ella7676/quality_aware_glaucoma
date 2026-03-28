# app.py
import streamlit as st
import torch
from PIL import Image
import numpy as np
import cv2

# import modul yang sudah ada
from modules.model import get_model
from modules.dataset import val_tf
from modules.utils import find_best_threshold

# ===============================
# CONFIG UI
# ===============================
st.set_page_config(page_title="Glaucoma Detection", layout="centered")

# ===============================
# DEVICE & MODEL
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model(device)
model.load_state_dict(torch.load("outputs/model_gon.pth", map_location=device))
model.eval()

# ===============================
# TRANSFORM
# ===============================
transform = val_tf

# ===============================
# PREDICT
# ===============================
def predict(image):
    img = image.convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.sigmoid(output).item()
    label = "Glaucoma (GON+)" if prob > 0.5 else "Normal (GON-)"
    confidence = prob if prob > 0.5 else 1 - prob
    return label, confidence, img_tensor

# ===============================
# GRAD-CAM
# ===============================
def generate_gradcam(model, img_tensor):
    gradients, activations = [], []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, inp, out):
        activations.append(out)

    target_layer = model.layer4[-1]
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(img_tensor)
    model.zero_grad()
    output.backward()

    grads = gradients[0]
    acts = activations[0]
    weights = grads.mean(dim=[2,3], keepdim=True)
    cam = (weights * acts).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam - cam.min()
    cam = cam / cam.max()
    cam = cam.detach().cpu().numpy()
    cam = cv2.resize(cam, (224,224))
    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return heatmap, cam

# ===============================
# AREA OF CONCERN
# ===============================
def get_area_of_concern(cam):
    thresh = np.percentile(cam, 85)
    mask = cam >= thresh
    coords = np.column_stack(np.where(mask))
    if len(coords) == 0:
        return None
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    return (x_min, y_min, x_max, y_max)

# ===============================
# HEADER
# ===============================
st.title("🧠 Glaucoma Detection System")
st.markdown("""
This system helps detect **potential glaucoma (GON+)** from retinal images  
using Artificial Intelligence.

👩‍⚕️ Designed for **supporting medical insight**, not replacing diagnosis.
""")
st.divider()

# ===============================
# UPLOAD
# ===============================
uploaded_file = st.file_uploader("📤 Upload Retinal Image", type=["jpg","jpeg","png"])

# ===============================
# MAIN STREAMLIT LOGIC
# ===============================
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)

    # kiri: gambar asli
    with col1:
        st.image(image, caption="Original Image", width='stretch')

    # prediksi
    label, confidence, tensor = predict(image)

    # gradcam
    heatmap, cam = generate_gradcam(model, tensor)
    img_np = np.array(image.resize((224,224)))
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    # area of concern
    bbox = get_area_of_concern(cam)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        overlay = cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # kanan: hasil AI
    with col2:
        st.image(overlay, caption="AI Analysis (Focus Area)", width='stretch')

    st.divider()

    # hasil prediksi
    if "Glaucoma" in label:
        st.error(f"🟥 Result: {label}")
    else:
        st.success(f"🟩 Result: {label}")

    st.metric("Confidence Level", f"{confidence*100:.2f}%")

    st.markdown("""
### 📌 Interpretation

- **Glaucoma (GON+)** → Possible indication of optic nerve damage  
- **Normal (GON-)** → No strong glaucoma indication detected  

### 🎨 Understanding the Colors (Grad-CAM)

- 🔴 **Red / Yellow** → Area most important for AI decision  
- 🟢 **Green** → Moderate attention  
- 🔵 **Blue** → Low importance  

### 🟥 Area of Concern
The **red box** highlights the most critical region the AI used  
to make its prediction.

### ⚠️ Important Note
This tool is for **educational & research purposes only**.  
Always consult an **ophthalmologist** for clinical diagnosis.
""")