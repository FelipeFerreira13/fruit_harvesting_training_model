import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os


root       = os.path.dirname(__file__)
model_path = root + "/GrapesCNNModel.pt"
image_path = root + "/Validate/20251118_182240.jpg"


test_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder(
    os.path.join(root, "train"),
    transform=test_transform
)

class_names = train_data.classes

print("Class names:", class_names)

class ConvolutionalNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 6, 3, 1)
        self.conv2 = nn.Conv2d(6, 16, 3, 1)

        self.fc1 = nn.Linear(54 * 54 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 3)

    def forward(self, X):
        X = F.relu(self.conv1(X))
        X = F.max_pool2d(X, 2, 2)

        X = F.relu(self.conv2(X))
        X = F.max_pool2d(X, 2, 2)

        X = X.view(-1, 54 * 54 * 16)

        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        X = self.fc3(X)

        return F.log_softmax(X, dim=1)



CNNmodel = ConvolutionalNetwork()

CNNmodel.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))

CNNmodel.eval()

print("Model loaded successfully.")


def predict_single_image(image_path, model, transform, class_names):
    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image)

    # From [3, 224, 224] to [1, 3, 224, 224]
    image_tensor = image_tensor.unsqueeze(0)

    model.eval()

    with torch.no_grad():
        output = model(image_tensor)

        probabilities = torch.exp(output)

        predicted_index = torch.max(probabilities, 1)[1].item()
        predicted_class = class_names[predicted_index]
        confidence = probabilities[0][predicted_index].item()

    print("\nPrediction result")
    print("-----------------")
    print("Image:", image_path)
    print("Predicted index:", predicted_index)
    print("Predicted class:", predicted_class)
    print(f"Confidence: {confidence * 100:.2f}%")

    print("\nAll class probabilities:")
    for i, class_name in enumerate(class_names):
        print(f"{class_name}: {probabilities[0][i].item() * 100:.2f}%")

    # Show image
    show_image(image_tensor[0], predicted_class, confidence)

    return predicted_class


def show_image(image_tensor, predicted_class, confidence):
    inv_normalize = transforms.Normalize(
        mean=[
            -0.485 / 0.229,
            -0.456 / 0.224,
            -0.406 / 0.225
        ],
        std=[
            1 / 0.229,
            1 / 0.224,
            1 / 0.225
        ]
    )

    image_for_display = inv_normalize(image_tensor)

    # Convert from PyTorch format [C, H, W] to image format [H, W, C]
    image_for_display = np.transpose(image_for_display.numpy(), (1, 2, 0))

    # Keep values between 0 and 1
    image_for_display = np.clip(image_for_display, 0, 1)

    plt.imshow(image_for_display)
    plt.title(f"Prediction: {predicted_class} ({confidence * 100:.2f}%)")
    plt.axis("off")
    plt.show()



predict_single_image(
    image_path=image_path,
    model=CNNmodel,
    transform=test_transform,
    class_names=class_names
)