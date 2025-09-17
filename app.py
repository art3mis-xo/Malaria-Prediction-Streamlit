import streamlit as st
from model_training import CustomCNN
from PIL import Image
from torchvision import transforms
import torch

# loaded_model = CustomCNN()
# loaded_model.load_satte_dict(torch.load("malaria_custom_cnn_model_2.pth"))
# loaded_model = torch.load('cnn_model_full.pth')
#print("============================================1")
loaded_model = CustomCNN()
loaded_model.load_state_dict(torch.load('malaria_custom_cnn_model_3.pth'))
loaded_model.eval()
#print("============================================2")
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), #will normalize to [0, 1] range
    # transforms.Normalize([0.5,0.5,0.5], [0.5, 0.5, 0.5]) # Normalizing to [-1, 1] range
])
#print("============================================3")
with st.form(key='get_input_form'):
    st.title("Malaria Cell Image Classification")
    uploaded_img = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_img is not None:
        img = Image.open(uploaded_img)
        input_tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            output = loaded_model(input_tensor)
            prediction = (output > 0.5).item()  # binary threshold
        st.image(img, caption="Uploaded Image", use_column_width=True)
        st.write(f"Prediction: {'Uninfected' if prediction else 'Parasitized'}")
    button = st.form_submit_button(label='Submit')
#print("============================================4")

