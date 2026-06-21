from pathlib import Path
import sys

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
APP_DIR = PROJECT_DIR / "app"
MODEL_PATH = PROJECT_DIR / "models" / "efficientnet_b0.pth"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(APP_DIR))

from model_architectures import get_model
from class_names import CLASS_NAMES


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_model():
    model = get_model(
        model_name="efficientnet_b0",
        num_classes=43,
        pretrained=False
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


st.set_page_config(
    page_title="Распознавание дорожных знаков",
    page_icon="🚦",
    layout="centered"
)

st.title("🚦 Распознавание дорожных знаков")

st.write("Загрузите изображение дорожного знака для классификации.")

uploaded_file = st.file_uploader(
    "Выберите изображение",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Загруженное изображение",
        use_container_width=True
    )

    model = load_model()

    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)

    class_id = predicted_class.item()

    st.success(f"Предсказание: {CLASS_NAMES[class_id]}")
    st.metric("Уверенность модели", f"{confidence.item() * 100:.2f}%")

    top5_prob, top5_idx = torch.topk(probabilities, k=5)

    st.subheader("Топ-5 предсказаний")

    for prob, idx in zip(top5_prob[0], top5_idx[0]):
        st.write(f"{CLASS_NAMES[idx.item()]} — {prob.item() * 100:.2f}%")