import torch
import os
import sys
import numpy as np
from PIL import Image
from torchvision import transforms
import torch.nn as nn
# from cornet.cornet_s import CORnet_S
from torchvision import models

def create_model(device, dnn):
    if dnn == 'alexnet':
        model = models.alexnet(pretrained=True)
        model.classifier[6] = torch.nn.Linear(4096, 4250) 
    if dnn == 'cornet_s':
        model = CORnet_S()
        model.decoder = nn.Sequential(
            model.decoder.avgpool,
            model.decoder.flatten,
            model.decoder.linear,
            nn.Linear(in_features=1000, out_features=4250), 
            model.decoder.output 
        )
    model = model.to(device)
    return model

class LinearizingEncoder(nn.Module):
    """The linearizing AlexNet of Table 1, in the place of the end-to-end encoder.

    model_path is models/encoder/sub-XX_alexnet_linear.pt in the output folder of rerun_v4/, or a symbolic link to it.
    The kernel PCA is read from models/linear/alexnet next to it (7 GB, kept on the GPU).
    """

    def __init__(self, model_path, regression, device):
        super().__init__()
        rerun = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'rerun_v4')
        if rerun not in sys.path:
            sys.path.append(rerun)
        from linear_encoder import LinearEncoder, load_backbone

        network = load_backbone('alexnet', None, 'cpu')
        network.load_state_dict(models.alexnet(pretrained=True).state_dict())
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(model_path))), 'linear', 'alexnet')
        self.encoder = LinearEncoder(network.to(device).eval(), folder, regression, device)

    def forward(self, images):
        return self.encoder(images)

def load_model_encoder(model_path, device):
    # The published checkpoint also stores its training arguments, which PyTorch >= 2.6 refuses by default
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    if 'beta' in checkpoint:
        return LinearizingEncoder(model_path, checkpoint, device).eval()
    model = create_model(device, 'alexnet')
    model.load_state_dict(checkpoint['best_model'])
    model.eval()
    return model

def preprocess_image(path, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)), 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])    
    image = Image.open(path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor

def generate_eeg(model, image_tensor, device):
    model.to(device)
    model.eval()
    with torch.no_grad():
        eeg_output = model(image_tensor).detach().cpu().numpy()
        eeg_output = np.reshape(eeg_output, (17, 250))
    return eeg_output

def save_eeg_signal(eeg_signal, save_dir, idx, category):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    file_name = f"{category}_{idx + 1}.npy" 
    file_path = os.path.join(save_dir, file_name)
    np.save(file_path, eeg_signal)

def encode_image_pool(image_paths, vlmodel, preprocess_train, device, batch_size=16):
    """CLIP embeddings of the pool images, in the order of image_paths"""
    embeds = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            images = [Image.open(p).convert("RGB") for p in image_paths[i:i + batch_size]]
            batch = torch.stack([preprocess_train(img) for img in images]).to(device)
            embeds.append(vlmodel.encode_image(batch).cpu())
    return torch.cat(embeds, dim=0)
