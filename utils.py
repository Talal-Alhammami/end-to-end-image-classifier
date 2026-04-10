import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models

def load_checkpoint(filepath, device):
    """
    Load a trained model checkpoint.
    Returns a ready-to-use model on the specified device.
    """
    # Load checkpoint
    checkpoint = torch.load(filepath, map_location=device)

    # Rebuild the model architecture (VGG16)
    model = models.vgg16(weights=None)  # weights=None because we load trained state_dict
    for param in model.parameters():
        param.requires_grad = False  # Freeze feature extractor

    # Restore classifier, weights, and class mapping
    model.classifier = checkpoint['classifier']
    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']

    # Move to device and set evaluation mode
    model.to(device)
    model.eval()

    return model

# Example usage
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#model = load_checkpoint('checkpoint.pth', device)

def process_image(image):
    ''' Scales, crops, and normalizes a PIL image for a PyTorch model,
        returns an Numpy array
    '''
    # TODO: Process a PIL image for use in a PyTorch model
    
    # Resize: shortest side = 256 (keep aspect ratio)
    width, height = image.size  # get image dimention
    if width > height:
        image = image.resize((int(width * 256 / height), 256))
    else:
        image = image.resize((256, int(height * 256 / width)))
        
    # Center crop 224x224 
    width, height = image.size
    left = (width - 224) / 2
    top = (height - 224) / 2
    right = left + 224
    bottom = top + 224
    image = image.crop((left, top, right, bottom))

    # Convert to NumPy and scale to [0, 1]
    np_image = np.array(image).astype(np.float32) / 255.0

    
    # Normalize using ImageNet mean and std
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np_image = (np_image - mean) / std

    # Reorder dimensions: HWC → CHW  : channel(RGB), Height, Width
    np_image = np_image.transpose((2, 0, 1))
    
    return np_image

def predict(image_path, model, device, topk=5):
    ''' Predict the class (or classes) of an image using a trained deep learning model.
    '''
    
    # TODO: Implement the code to predict the class from an image file
    #image processing
    image = Image.open(image_path).convert("RGB") # load image, convert to RGB
    np_image = process_image(image) # resize,center crop , normalize, channel reorder
    image = torch.from_numpy(np_image).float() # convert to tensor with float datatype 
    image = image.unsqueeze(0)  # adds a batch dimension: (3,224,224) → (1,3,224,224)
    image = image.to(next(model.parameters()).device) #move tensor to the same device as the model
    model.to(device)
    model.eval() # evaluation mode, disable dropout
    #Disable gradient tracking, saves memory, speeds up inference prevents backprop
    with torch.no_grad(): 
        outputs = model(image) # Forward pass
        probs = torch.exp(outputs) # Convert log-prob to prob

        
        # Extract the top-K prob and corresponding class indices
        # top_probs: highest K probabilities
        # top_indices: indices of prob in output tensor
        top_probs, top_indices = probs.topk(topk, dim=1) #shape: (1, topk)

    # convert to numpy
    # Remove the batch dimension (size 1) and move to CPU
    #numpy dosn't work in GPU

    top_probs = top_probs.cpu().numpy().squeeze()
    top_indices = top_indices.cpu().numpy().squeeze()

    # convert mapping
    # Convert indices to class labels switch (class_to_idx) dictionary:
    idx_to_class = {v: k for k, v in model.class_to_idx.items()}

    # convert indices to classes (labels) 
    top_classes = [idx_to_class[idx] for idx in top_indices]

    # top_probs: prob of the top-K predictions
    # top_classes: class labels (flower IDs)    
    return top_probs, top_classes

def plot_prediction(image_path, probs, names):
    image = Image.open(image_path).convert("RGB")

    fig, (ax1, ax2) = plt.subplots(figsize=(6, 9), nrows=2)

    # Show image
    ax1.imshow(image)
    ax1.set_title(names[0])
    ax1.axis("off")

    # Show probabilities
    ax2.barh(names[::-1], probs[::-1])
    ax2.set_xlabel("Probability")

    plt.tight_layout()
    plt.savefig("prediction.png")
    plt.close()
    print("Plot saved as prediction.png")
