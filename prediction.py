import cv2
import torch
import numpy as np
from torchvision import transforms
from model.predict_model import PredictModel


# Load pretrained model
def load_model(file_name, model):
    checkpoint = torch.load(file_name, map_location=torch.device('cpu'))
    model.model.load_state_dict(checkpoint['network'])


# Prepare CNN input
def parse_sample(img_gray, num=0):
    source = np.zeros(img_gray.shape)

    for i in range(1, img_gray.shape[0] - 1):
        for j in range(1, img_gray.shape[1] - 1):
            if (i + j) % 2 == num:
                source[i - 1, j] = img_gray[i - 1, j]
                source[i + 1, j] = img_gray[i + 1, j]
                source[i, j - 1] = img_gray[i, j - 1]
                source[i, j + 1] = img_gray[i, j + 1]

    if num == 1:
        source = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE)

    source = np.expand_dims(source, axis=2)
    return source


# ---------------- MAIN ----------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create model
model = PredictModel(device)

# Load trained weights
load_model("model_parameter/model_state.pth", model)

print(" Model Loaded Successfully")

# Read image
img = cv2.imread("input.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, (512, 512))
gray = np.array(gray, dtype=np.float32)

# Prepare CNN input
input_image = parse_sample(gray, num=0)

# Convert to tensor
input_image = transforms.ToTensor()(input_image)
input_image = input_image.unsqueeze(1)
input_image = input_image.type(torch.FloatTensor).to(device)

# Prediction
predicted_image = model.test_on_batch(input_image)
predicted_image = predicted_image.squeeze(1).squeeze(0)
predicted_image = predicted_image.cpu().numpy()
predicted_image = np.around(predicted_image)

cv2.imwrite("predicted_id.png", predicted_image)
print("Predicted image saved!")

print("Prediction Successful!")
print("Output Shape:", predicted_image.shape)