from __future__ import print_function
import torch
import torch.optim as optim
from torchvision import datasets, transforms
from tqdm import tqdm
import torch.nn.functional as F
from torchsummary import summary
from model_3 import Net
import torch.nn as nn


# Train Phase transformations
train_transforms = transforms.Compose([
                                      #  transforms.Resize((28, 28)),
                                      #  transforms.ColorJitter(brightness=0.10, contrast=0.1, saturation=0.10, hue=0.1),
                                       transforms.RandomRotation((-7.0, 7.0), fill=(1,)),
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,), (0.3081,)) # The mean and std have to be sequences (e.g., tuples), therefore you should add a comma after the values.
                                       # Note the difference between (0.1307) and (0.1307,)
                                       ])

# Test Phase transformations
test_transforms = transforms.Compose([
                                      #  transforms.Resize((28, 28)),
                                      #  transforms.ColorJitter(brightness=0.10, contrast=0.1, saturation=0.10, hue=0.1),
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,), (0.3081,))
                                       ])

train = datasets.MNIST('./data', train=True, download=True, transform=train_transforms)
test = datasets.MNIST('./data', train=False, download=True, transform=test_transforms)


SEED = 1

# CUDA?
cuda = torch.cuda.is_available()
print("CUDA Available?", cuda)

# For reproducibility
torch.manual_seed(SEED)

if cuda:
    torch.cuda.manual_seed(SEED)

# dataloader arguments - something you'll fetch these from cmdprmt
dataloader_args = dict(shuffle=True, batch_size=128, num_workers=4, pin_memory=True) if cuda else dict(shuffle=True, batch_size=64)

# train dataloader
train_loader = torch.utils.data.DataLoader(train, **dataloader_args)

# test dataloader
test_loader = torch.utils.data.DataLoader(test, **dataloader_args)




train_losses = []
test_losses = []
train_acc = []
test_acc = []

train_losses = []
test_losses = []
train_acc = []
test_acc = []

def train(model, device, train_loader, optimizer, epoch):
  model.train()
  pbar = tqdm(train_loader)
  correct = 0
  processed = 0
  for batch_idx, (data, target) in enumerate(pbar):
    # get samples
    data, target = data.to(device), target.to(device)

    # Init
    optimizer.zero_grad()
    # In PyTorch, we need to set the gradients to zero before starting to do backpropragation because PyTorch accumulates the gradients on subsequent backward passes.
    # Because of this, when you start your training loop, ideally you should zero out the gradients so that you do the parameter update correctly.

    # Predict
    y_pred = model(data)

    # Calculate loss
    loss = F.nll_loss(y_pred, target)
    train_losses.append(loss)

    # Backpropagation
    loss.backward()
    optimizer.step()

    # Update pbar-tqdm

    pred = y_pred.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
    correct += pred.eq(target.view_as(pred)).sum().item()
    processed += len(data)

    pbar.set_description(desc= f'Loss={loss.item()} Batch_id={batch_idx} Accuracy={100*correct/processed:0.2f}')
    train_acc.append(100*correct/processed)

def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    test_losses.append(test_loss)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

    test_acc.append(100. * correct / len(test_loader.dataset))

    return test_loss

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")


from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR

model =  Net().to(device)
summary(model, input_size=(1, 28, 28))
model =  Net().to(device)
# Improved optimizer with better convergence
optimizer = optim.SGD(model.parameters(), lr=0.03, momentum=0.9, weight_decay=1e-4)

# Multi-stage LR scheduling for optimal convergence
# Stage 1: StepLR for initial fast convergence (epochs 0-9)
scheduler1 = StepLR(optimizer, step_size=5, gamma=0.7)

# Stage 2: Conservative cosine annealing for stable fine-tuning (epochs 10-19)
# Use lower max LR and no restarts to prevent fluctuations
scheduler2 = CosineAnnealingLR(optimizer, T_max=10, eta_min=5e-5)

# Backup scheduler for plateaus (more conservative)
backup_scheduler = ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3,
    threshold=0.001, min_lr=1e-5
)

# Current scheduler reference
current_scheduler = scheduler1
criterion = nn.CrossEntropyLoss()

EPOCHS = 20  # Extended for better convergence

for epoch in range(EPOCHS):
    print(f"EPOCH: {epoch}")

    # Switch scheduler at epoch 10
    if epoch == 10:
        current_scheduler = scheduler2
        print("Switched to CosineAnnealingLR scheduler for stable fine-tuning")

    train(model, device, train_loader, optimizer, epoch)
    test_loss = test(model, device, test_loader)

    # Step the appropriate scheduler
    if epoch >= 10:
        # Use both cosine annealing and backup plateau scheduler for fine-tuning
        current_scheduler.step()
        backup_scheduler.step(test_loss)
    else:
        current_scheduler.step()

    # Print current LR for monitoring
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Current LR: {current_lr:.6f}")