from PIL import Image
from torchvision import transforms
import os
import datetime


# Input image
image_path = os.path.dirname(__file__) + "/Yellow/20260619_112004.jpg"

# Output folder
output_folder = os.path.dirname(__file__) + "/train/Yellow"
os.makedirs(output_folder, exist_ok=True)

# Load image
image = Image.open(image_path).convert("RGB")

# Random transformations
augment_transform = transforms.Compose([
    transforms.RandomRotation(degrees=30),          
    transforms.RandomHorizontalFlip(p=0.5),        
    transforms.RandomVerticalFlip(p=0.2),          
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),                                            
    transforms.RandomResizedCrop(
        size=(224, 224),
        scale=(0.8, 1.0)
    )                                             
])


num_copies = 5

for i in range(num_copies):
    augmented_image = augment_transform(image)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    save_path = os.path.join(output_folder, f"{timestamp}_{i+1}.jpg")
    augmented_image.save(save_path)

print(f"{num_copies} augmented images saved in: {output_folder}")