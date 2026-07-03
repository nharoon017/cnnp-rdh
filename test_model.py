import torch
from model.predict_model import PredictModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PredictModel(device)

checkpoint = torch.load(
    "model_parameter/model_state.pth",
    map_location=device
)

model.model.load_state_dict(checkpoint["network"])

print("Model loaded successfully!")