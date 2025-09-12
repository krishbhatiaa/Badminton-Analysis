# badminton_shot_analysis.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image

# --------- Define Shot Classes ---------
shot_classes = ["smash", "clear", "drop", "net"]

# --------- Load Pretrained Model (ResNet18) ---------
class BadmintonShotClassifier(nn.Module):
    def __init__(self, num_classes=len(shot_classes)):
        super(BadmintonShotClassifier, self).__init__()
        self.base_model = models.resnet18(pretrained=True)
        in_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.base_model(x)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BadmintonShotClassifier()
# 🔹 In real use, load your trained weights here
# model.load_state_dict(torch.load("models/checkpoints/shot_model.pth", map_location=device))
model.eval()
model.to(device)

# --------- Image Preprocessing ---------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225]),
])

def predict_shot(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
    except:
        print("❌ Error: Image not found or invalid file path!")
        return

    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
    
    print(f"Predicted Shot: {shot_classes[pred_class]}")
    print(f"Confidence: {probs[0][pred_class].item():.2f}")

# --------- Example Run ---------
if __name__ == "__main__":
    image_path = input("Enter path of badminton photo: ")
    predict_shot(image_path)
