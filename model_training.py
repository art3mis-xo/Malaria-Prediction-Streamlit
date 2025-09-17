#model_training.py
#dataset link: https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria
import torch
import torch.nn as nn
import os
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import matplotlib
# matplotlib.use('TkAgg')
import torchvision
from torchvision.datasets import ImageFolder
import torchvision.models as models

# Custom CNN moddel
class CustomCNN(nn.Module):
    def __init__(self):
        super(CustomCNN, self).__init__()
        #in_channels=3 (RGB image),
        #out_channels=16 (learn 16 filters), how many different patterns the network learns to detect at each layer.
        #                Increasing by powers of 2 (16 → 32 → 64) is a standard design pattern.
        # kernel_size=3x3,
        # padding=1 (preserves image size).
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # self.flatten = nn.Flatten()
        # self.layer1 = nn.Linear(64 * 16 * 16, 256)
        # self.relu4 = nn.ReLU()
        # self.dropout = nn.Dropout(0.3)
        # self.layer2 = nn.Linear(256, 1)  # 2 classes
        # self.sigmoid = nn.Sigmoid()

        # can also be like this: 
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 16 * 16, 512)  # First FC
        self.relu_fc1 = nn.ReLU()

        self.fc2 = nn.Linear(512, 256)          # Second FC
        self.relu_fc2 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)         # Dropout layer
        self.fc3 = nn.Linear(256, 1)            # Final output (binary)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)   

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)

        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu_fc1(x)
        x = self.fc2(x)
        x = self.relu_fc2(x)
        x = self.dropout(x)
        x = self.fc3(x)
        x = self.sigmoid(x)  # Output layer for binary classification

        return x
#print("=============================================0")

if __name__ == "__main__":
    # Loading the dataset
    image_dir = "./cell_images"
    print(os.listdir(image_dir))
    #print("============================================1")

    # Image preprocessing
    #first checking the images formats and sizes
    sample_image_path = os.path.join("cell_images", "Parasitized", "C100P61ThinF_IMG_20150918_144104_cell_162.png")
    img = Image.open(sample_image_path)
    print("img:", img)
    print("Image path:", sample_image_path)
    print("Image format:", img.format)    
    print("Image size (WxH):", img.size)  
    print("Image mode:", img.mode)        
    #print("============================================2")

    sample_image_path = os.path.join("cell_images", "Uninfected", "C1_thinF_IMG_20150604_104722_cell_9.png")
    img = Image.open(sample_image_path)
    print("Image path:", sample_image_path)
    print("Image format:", img.format)    
    print("Image size (WxH):", img.size)  
    print("Image mode:", img.mode)        
    #print("============================================3")

    # Data preprocessing defining
    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), #will normalize to [0, 1] range
        # transforms.Normalize([0.5,0.5,0.5], [0.5, 0.5, 0.5]) # Normalizing to [-1, 1] range
    ])

    dataset = ImageFolder(root=image_dir, transform = transform)
    print("classes: ", dataset.classes)
    print("len of dataset: ", len(dataset))
    #print("============================================4")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    # documentation for DataLoader: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    print("============================================5")

    images, labels = next(iter(train_loader)) #data preprocessing transform happens here!?
    print("Batch shape:", images.shape)     # Should be [32, 3, 128, 128]
    print("Min pixel value:", images.min()) # Should be close to -1.0
    print("Max pixel value:", images.max()) # Should be close to +1.0
    print("============================================6")
    grid = torchvision.utils.make_grid(images[:8], nrow=4)
    plt.imshow(grid.permute(1, 2, 0))
    plt.title([dataset.classes[label] for label in labels[:8]])
    plt.axis("off")
    # plt.show()
    plt.savefig("sample_batch.png")
    print("Saved image grid to sample_batch.png ✅")
    #print("============================================7")


    #print("============================================8")

    # Model instance creation
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    model = CustomCNN()
    model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    #print("============================================9")

    # Training loop
    num_epochs = 20
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels.unsqueeze(1).float())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")    
    #print("============================================10") 

    # Save the model
    model_path = "malaria_custom_cnn_model_3.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path} ✅")
    #print("============================================11")
