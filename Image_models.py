import numpy as  np
import pandas as pd
import torch
import torch.nn as nn
import torch.functional as F
from torch.utils.data import DataLoader,TensorDataset
from torchmetrics import Accuracy,Precision,Recall
from torchvision import models
from torch.utils.data import random_split
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Loading dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# Turning the training dataset into valdition and training
# Define the lengths
train_size = 45000
val_size = 5000

# Perform the split
# Use a generator with a fixed seed for reproducibility
train_subset, val_subset = random_split(
    trainset, 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

#  Create DataLoaders
train_loader = torch.utils.data.DataLoader(train_subset, batch_size=64, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_subset, batch_size=64, shuffle=False)
test_loader = DataLoader(testset,batch_size=64,shuffle=False)

# The models

## Simple CNN

class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel,self).__init__()
        self.model = nn.Sequential(
            # Layer 1: 32x32 -> 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1), 
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), 
            
            # Layer 2: 16x16 -> 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Layer 3: 8x8 -> 6x6 (no padding here to shrink it slightly)
            nn.Conv2d(64, 128, kernel_size=3, padding=0),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Flatten(),
            # 6*6*128 = 4608
            nn.Linear(6 * 6 * 128, 10) 
        )

    def forward(self, x):
        return self.model(x)

## Deep CNN

class DeepCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(DeepCNN, self).__init__()
        
        # Layer 1: 32x32 -> 32x32 (with padding=1)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Layer 2: 32x32 -> 16x16 (via MaxPool)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Layer 3: 16x16 -> 8x8 (via MaxPool)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Layer 4: 8x8 -> 4x4 (via MaxPool)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Layer 5: 4x4 -> 2x2 (via MaxPool)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Final Classifier
        # After 4 pools, 32x32 becomes 2x2. 512 channels * 2 * 2 = 2048
        self.fc = nn.Linear(512 * 2 * 2, num_classes)

    def forward(self, x):
        # Block 1 & 2
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        
        # Block 3 & 4
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool(torch.relu(self.bn4(self.conv4(x))))
        
        # Block 5 (No pooling here if you want to keep it 2x2)
        x = torch.relu(self.bn5(self.conv5(x)))
        
        # Flatten
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x 
    
## resnet18

def get_resnet18(num_classes=10):
    # Load the standard ResNet-18
    model = models.resnet18(weights=None)
    
    # 1. Modify the first convolution:
    # Standard ResNet uses 7x7 with stride 2. 
    # For 32x32, we use 3x3 with stride 1 to preserve detail.
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    
    # 2. Remove the initial MaxPool layer:
    # This prevents the image from shrinking too fast.
    model.maxpool = nn.Identity()
    
    # 3. Modify the final Fully Connected layer:
    # Standard ResNet outputs 1000 classes. We need num_classes.
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

## The training function

def model_train_once(model,criterion,optimizer,train_loader):
  """
  A function to train a model once so we can make sure 
  to early stop
  Parameters:
    model -> the model to train
    criterion -> the criterion used
    optimizer -> optimizer used
    train_loader -> the data loader of the training dataset
  Returns 
    the loss of the model in that epoch
  """
  model.train()
  running_loss = 0.0
  for inputs,labels in train_loader:
    inputs, labels = inputs.to(device), labels.to(device)

    optimizer.zero_grad()

    outputs = model(inputs)

    loss = criterion(outputs,labels)

    loss.backward()

    optimizer.step()

    running_loss += loss.item()

  return running_loss

## The Valdiation Function

def validate(model,val_loader,criterion):
  """
  Validate the model once and check its loss
  Parameters:
    model -> the model to train
    criterion -> the criterion used
    val_loader -> the data loader of the validation dataset
  Returns 
    the loss of the model in that epoch
  
  """
  
  model.eval() # Set model to evaluation mode (fixes Batchnorm/Dropout)
  val_loss = 0.0
  with torch.no_grad(): # Disable gradient calculation to save memory/time
      for inputs, labels in val_loader:
          inputs, labels = inputs.to(device), labels.to(device)
          outputs = model(inputs)
          loss = criterion(outputs, labels)
          val_loss += loss.item()
      return val_loss

## Early stopping to make sure we aren't overfitting

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        """
        patience: How many epochs to wait after last time validation loss improved.
        min_delta: Minimum change in the monitored quantity to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_model_with_early_stopping(model, criterion, optimizer, train_loader, val_loader, 
                                   patience=3, min_delta=0.01, epochs=100, save_path='best_model.pth'):
    train_losses = []
    valid_losses = []
    best_val_loss = float('inf')
    
    early_stopper = EarlyStopping(patience=patience, min_delta=min_delta)

    for epoch in range(epochs):
        # 1. Train Phase
        raw_train_loss = model_train_once(model, criterion, optimizer, train_loader)
        avg_train_loss = raw_train_loss / len(train_loader)
        
        # 2. Validation Phase
        raw_val_loss = validate(model, val_loader, criterion)
        avg_val_loss = raw_val_loss / len(val_loader)

        # Record metrics
        train_losses.append(avg_train_loss)
        valid_losses.append(avg_val_loss)

        # 3. Save Best Model Logic
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Epoch {epoch+1}: New best validation loss ({avg_val_loss:.4f})! Model saved.")

        # 4. Early Stopping Check
        early_stopper(avg_val_loss)
        if early_stopper.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}.")
            break
            
    # Load the best weights back into the model before returning
    model.load_state_dict(torch.load(save_path))
    
    return train_losses, valid_losses

# Training 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelCNN = CNNModel().to(device)
optimizerCNN = torch.optim.Adam(modelCNN.parameters(),lr=0.001)
criterionCNN = nn.CrossEntropyLoss()

modelDeepCNN = DeepCNN().to(device)
optimizerDeepCNN = torch.optim.Adam(modelDeepCNN.parameters(),lr=0.001)
criterionDeepCNN = nn.CrossEntropyLoss()

model_resnet = get_resnet18().to(device)
optimizerResnet = torch.optim.Adam(model_resnet.parameters(),lr=0.001)
criterionResnet = nn.CrossEntropyLoss()

# Train CNN
history_CNN = train_model_with_early_stopping(modelCNN,criterionCNN,optimizerCNN,train_loader,val_loader,save_path='CNN_Model.pth')

# Train DeepCNN
history_deep = train_model_with_early_stopping(modelDeepCNN, criterionDeepCNN, optimizerDeepCNN, train_loader, val_loader, save_path='deep_cnn.pth')

# Train ResNet
history_resnet = train_model_with_early_stopping(model_resnet, criterionResnet, optimizerResnet, train_loader, val_loader, save_path='resnet.pth')

## Plotting the Training vs validaion loss
def plotTrainVsVal(history):
  plt.figure(figsize=(10, 6))
  plt.plot(history[0], label='Training Loss', color='blue', lw=2)
  plt.plot(history[1], label='Validation Loss', color='red', lw=2)

  # Marking the early stopping point
  plt.axvline(x=len(history[0])-1, color='gray', linestyle='--', label='Early Stop')

  plt.title('Training vs. Validation Loss')
  plt.xlabel('Epochs')
  plt.ylabel('Average Cross Entropy Loss')
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.show()

## plotting
#CNN
plotTrainVsVal(history_CNN)
#Deep
plotTrainVsVal(history_deep)
#resnet
plotTrainVsVal(history_resnet)

# Testing
def model_test(model,criterion,loader,num_classes=10):
  accuracy_metric = Accuracy(task="multiclass", num_classes=num_classes).to(device)
  precision_metric = Precision(task="multiclass", num_classes=num_classes, average=None).to(device)
  recall_metric = Recall(task="multiclass", num_classes=num_classes, average=None).to(device)
  model.eval()  # Set model to evaluation mode
  predictions = []
  true_labels = []

  with torch.no_grad():
      for inputs, labels in loader:
          inputs, labels = inputs.to(device), labels.to(device)

          # Forward pass
          logits = model(inputs)

          # Get the index of the max logit (predicted class)
          preds = torch.argmax(logits, dim=1)

          # Store for metric calculation
          predictions.append(preds)
          true_labels.append(labels)

  # Concatenate all batches into single tensors
  predictions = torch.cat(predictions)
  true_labels = torch.cat(true_labels)

  # Calculate Accuracy (Scalar)
  accuracy = accuracy_metric(predictions, true_labels).item()

  # Calculate Precision and Recall per class and convert to lists
  precision = precision_metric(predictions, true_labels).tolist()
  recall = recall_metric(predictions, true_labels).tolist()
  print(f"Test Accuracy: {accuracy:.4f}")
  for i in range(10):
      print(f"Class {i} -> Precision: {precision[i]:.4f}, Recall: {recall[i]:.4f}")

model_test(modelCNN,criterionCNN,test_loader)
model_test(modelDeepCNN,criterionDeepCNN,test_loader)
model_test(model_resnet,criterionResnet,test_loader)

