import argparse
import os

import torch
from torch import nn, optim
from torch.utils.data import DataLoader 
from torchvision import datasets, models, transforms
from torchvision.models import vgg16, VGG16_Weights, vgg13, VGG13_Weights


def parse_args():
    #Parse command-line arguments.
    parser = argparse.ArgumentParser(
        description="Train image classifier to detect flower type"
    )

    # Basic usage: python train.py data_directory
    parser.add_argument(
        "data_dir",
        type=str,
        help="flowers dataset directory path",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=".",
        help="Directory to save checkpoint (default: current directory)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="vgg16",
        choices=["vgg16", "vgg13"],
        help='Choose architecture: "vgg16" or "vgg13" (default: vgg16)',
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--hidden_units",
        type=int,
        default=512,
        help="Hidden units in classifier (default: 512)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Dropout probability (default: 0.5)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of epochs (default: 5)",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU for training if available",
    )

    return parser.parse_args()

def main():
    """ Train the neural network and save checkpoint """
    args = parse_args()

    # select device
    device = torch.device(
        "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
        )
    #data directory paths
    train_dir = os.path.join(args.data_dir, "train")
    valid_dir = os.path.join(args.data_dir, "valid")

    # Define transforms for training and validation sets
    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomRotation(30),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
        "valid": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
    }

    # Load datasets
    image_datasets = {
        'train': datasets.ImageFolder(train_dir,
                                      transform=data_transforms['train']),
        'valid': datasets.ImageFolder(valid_dir,
                                      transform=data_transforms['valid']),
    }
    
    # Define dataloaders
    dataloaders = {
        'train': DataLoader(image_datasets['train'],
                                            batch_size=64,
                                            shuffle=True),
        'valid': DataLoader(image_datasets['valid'],
                                            batch_size=64,
                                            shuffle=False),
    }

    # 1) Load a pretrained network (two architectures)
    if args.arch == "vgg16":
        model = vgg16(weights=VGG16_Weights.DEFAULT)

    else:
        model = vgg13(weights=VGG13_Weights.DEFAULT)

    # 2) Freeze parameters (feature extractor)
    for param in model.parameters():
        param.requires_grad = False

    # 3) define classifier (ReLU + Dropout)
    input_features = model.classifier[0].in_features
    num_classes = 102

    model.classifier = nn.Sequential(
        nn.Linear(input_features, args.hidden_units),
        nn.ReLU(),
        nn.Dropout(args.dropout),
        nn.Linear(args.hidden_units, num_classes),
        nn.LogSoftmax(dim=1)
        )
    
    model.to(device)

    # 4) Loss & optimizer 
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.classifier.parameters(),lr=args.learning_rate)

    # 5) Training Loop
    epochs = args.epochs
    print_every = 51

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0
        
        for step, (images, labels) in enumerate(dataloaders['train'], 1):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        
        # -------------------------
        # Validation
        # -------------------------
            if step % print_every == 0:
                model.eval()
                validation_loss = 0
                accuracy = 0
                total = 0
                correct = 0

                with torch.no_grad():
                    for v_images, v_labels in dataloaders['valid']:
                        v_images, v_labels = v_images.to(device), v_labels.to(device)
                        v_outputs = model(v_images)
                        v_loss = criterion(v_outputs, v_labels)
                        validation_loss += v_loss.item()

                        probs = torch.exp(v_outputs)
                        preds = probs.argmax(dim=1)
                        correct += (preds == v_labels).sum().item() # Count correct predictions in this batch
                        total += v_labels.size(0) # Count all validation samples
                
                    valid_accuracy = correct / total # Compute overall validation accuracy across all samples
                    valid_loss = validation_loss / len(dataloaders['valid']) # Compute average validation loss per batch


                print(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Step {step}/{len(dataloaders['train'])} | "
                    f"Train Loss: {running_loss/print_every:.3f} | "
                    f"Valid Loss: {valid_loss:.3f} | "
                    f"Valid Acc: {valid_accuracy*100:.2f}%"
                )

                running_loss = 0
                model.train()

    #save checkpoint
    # Attach class mapping
    model.class_to_idx = image_datasets['train'].class_to_idx

    # Create checkpoint dictionary
    checkpoint = {
        'architecture': args.arch,
        'classifier': model.classifier,
        'state_dict': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epochs': args.epochs,
        'class_to_idx': model.class_to_idx
        }
                
                
    checkpoint_path = os.path.join(args.save_dir, "checkpoint.pth")
    #Save the checkpoint dictionary
    torch.save(checkpoint, 'checkpoint.pth')
    
    print(f" Checkpoint saved successfully to: {checkpoint_path}")


if __name__ == "__main__":
    main()

