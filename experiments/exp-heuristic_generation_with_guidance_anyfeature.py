import argparse
import os

if __name__ == '__main__':  # parsed before the slow imports and model loading
    parser = argparse.ArgumentParser(description="EEG-guided image generation, one closed loop per target image.")
    parser.add_argument("--start", type=int, default=0, help="index of the first target image")
    parser.add_argument("--end", type=int, default=200, help="stop before this target index")
    parser.add_argument("--num_loops", type=int, default=10, help="closed-loop rounds per target")
    parser.add_argument("--alpha", type=float, default=0.1, help="direct-reward weight, Eq. (1)")
    parser.add_argument("--beta", type=float, default=0.1, help="reward-propagation weight, Eq. (2)")
    parser.add_argument("--top_k", type=int, default=4, help="number of best images per round in Eqs. (1) and (2)")
    parser.add_argument("--raw_scores", action="store_true",
                        help="omit the division by the standard deviation in Eq. (3), as in version 3 of the paper")
    parser.add_argument("--generator", choices=["lightning", "turbo"],
                        help="SDXL-Lightning (default, used in the paper) or SDXL-Turbo (faster, 512 x 512)")
    parser.add_argument("--steps", type=int, choices=[1, 2, 3, 4, 8],
                        help="denoising steps per image: 8 for lightning, 1 to 4 for turbo (default: 4)")
    args = parser.parse_args()
    if args.generator:
        os.environ["MINDPILOT_GENERATOR"] = args.generator
    if args.steps:
        os.environ["MINDPILOT_GENERATOR_STEPS"] = str(args.steps)

proxy = os.environ.get("MINDPILOT_PROXY")
if proxy:
    os.environ['http_proxy'] = proxy
    os.environ['https_proxy'] = proxy

import numpy as np
import torch
import sys
import random
from PIL import Image
from scipy.special import softmax
import open_clip
from mne.time_frequency import psd_array_multitaper
import torch.nn.functional as F
import torch.nn as nn
from scipy.special import softmax
from datetime import datetime
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
# from torchvision import transforms
from torchvision import models
from model.utils import encode_image_pool, load_model_encoder, generate_eeg, save_eeg_signal
import matplotlib.pyplot as plt
from model.custom_pipeline_low_level import Generator4Embeds, generator_steps
from IPython.display import display
import torchvision.transforms as transforms
from model.ATMS_retrieval import ATMS, get_eeg_features

import numpy as np
from util import save_eeg, get_gteeg
from pool_retrieval import sample_parent_neighbors
from value_table import ValueTable
import einops
from model.pseudo_target_model import PseudoTargetModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import logging
logging.getLogger("diffusers").setLevel(logging.WARNING)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Configure image and embed directories
image_dir = os.environ.get("MINDPILOT_IMAGE_DIR", os.path.join(PROJECT_ROOT, "test_images"))
embed_dir = os.environ.get("MINDPILOT_EEG_EMBED_DIR", os.path.join(PROJECT_ROOT, "data", "clip_embed"))
if not (os.path.isdir(image_dir) and os.path.isdir(embed_dir)):
    raise SystemExit(f"Missing {image_dir} or {embed_dir}. Run: python experiments/prepare_assets.py")

model_type = 'ViT-H-14'

generator_name = os.environ.get("MINDPILOT_GENERATOR", "lightning")
num_steps = generator_steps(generator_name, os.environ.get("MINDPILOT_GENERATOR_STEPS"))

vlmodel, preprocess_train, feature_extractor = open_clip.create_model_and_transforms(
    model_type, pretrained='laion2b_s32b_b79k', precision='fp32', device = device)
vlmodel.to(device)


generator = Generator4Embeds(device=device, backbone=generator_name, steps=num_steps)
print(f"Generator: {generator_name}, {num_steps} steps per image")

pipe = generator.pipe


# Get all image and embed paths, sorted to ensure one-to-one correspondence
image_list = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))])
embed_list = sorted([f for f in os.listdir(embed_dir) if f.endswith('_embed.pt')])



def main_loop(target_idx, num_loops=10, alpha=0.1, beta=0.1, top_k=4, standardize=True):
    assert target_idx < len(image_list), f"target_idx exceeds image count range ({len(image_list)})"
    assert target_idx < len(embed_list), f"target_idx exceeds embed count range ({len(embed_list)})"

    target_image_path = os.path.join(image_dir, image_list[target_idx])
    target_eeg_embed_path = os.path.join(embed_dir, embed_list[target_idx])
    print(f"Current index: {target_idx}")
    print(f"Image: {target_image_path}")
    print(f"eeg_embed: {target_eeg_embed_path}")

    # Remaining parameters unchanged
    sub = 'sub-01'
    fs = 250
    selected_channel_idxes = slice(None)
    random.seed(43)
    np.random.seed(43)
    dnn = 'alexnet'
    encoding_model_path = os.environ.get(
        "MINDPILOT_ENCODING_MODEL",
        os.path.join(PROJECT_ROOT, "checkpoints", "encoding", sub, dnn, "model_state_dict.pt"),
    )
    target_feature = torch.load(target_eeg_embed_path)
    f_encoder = os.environ.get(
        "MINDPILOT_EEG_ENCODER",
        os.path.join(PROJECT_ROOT, "checkpoints", "eeg_encoder", sub, "ATM_S_reconstruction_scale_0_1000_40.pth"),
    )
    checkpoint = torch.load(f_encoder, map_location=device)
    eeg_model = ATMS()
    eeg_model.load_state_dict(checkpoint['eeg_model_state_dict'])

    save_path = os.environ.get("MINDPILOT_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs", "iclr2026"))
    os.makedirs(save_path, exist_ok=True)

    def preprocess_image(image_path, device):
        transform = transforms.Compose([
            transforms.Resize((224, 224)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        return image_tensor

    def generate_eeg_from_image_paths(model_path, test_image_list, device):
        synthetic_eegs = []
        model = load_model_encoder(model_path, device)
        for idx, image_path in enumerate(test_image_list):
            image_tensor = preprocess_image(image_path, device)
            synthetic_eeg = generate_eeg(model, image_tensor, device)
            synthetic_eegs.append(synthetic_eeg)
        synthetic_eegs = np.asarray(synthetic_eegs)
        return synthetic_eegs


    def load_target_feature(encoding_model_path, target_image_path, fs, selected_channel_idxes, device):
        target_signal = generate_eeg_from_image_paths(encoding_model_path, [target_image_path], device=device)

        # if selected_channel_idxes==slice(None):        
        #     selected_target_signal = target_signal[:, :]
        # else:
        selected_target_signal = target_signal[selected_channel_idxes, :]                
        target_psd, _ = psd_array_multitaper(selected_target_signal, fs, adaptive=True, normalization='full', verbose=0)
        return torch.from_numpy(target_psd.flatten()).unsqueeze(0)

    def get_image_pool(image_set_path):
        test_images_path = []
        for root, dirs, files in os.walk(image_set_path):
            for file in sorted(files):
                if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    test_images_path.append(os.path.join(root, file))
        return test_images_path

    test_images_path = get_image_pool(image_dir)
    print(f"test_images_path {test_images_path}")

    if target_image_path in test_images_path:
        test_images_path.remove(target_image_path)

    len(test_images_path)

    def generate_eeg_from_image(model_path, images, device):
        synthetic_eegs = []
        model = load_model_encoder(model_path, device)
        for idx, image in enumerate(images):
            image_tensor = preprocess_generated_image(image, device)
            synthetic_eeg = generate_eeg(model, image_tensor, device)
            synthetic_eegs.append(synthetic_eeg)
            # category = category_list[idx]
            # save_eeg_signal(synthetic_eeg, save_dir, idx, category)
        return synthetic_eegs

    def preprocess_generated_image(image, device):
        transform = transforms.Compose([
            transforms.Resize((224, 224)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])    

        image_tensor = transform(image).unsqueeze(0).to(device)
        return image_tensor

    def calculate_loss_from_eeg_path(eeg_path, target_feature, fs, selected_channel_idxes):
        # eeg = np.load(eeg_path, allow_pickle=True)
        # selected_eeg = eeg[selected_channel_idxes, :]
        # psd, _ = psd_array_multitaper(selected_eeg, fs, adaptive=True, normalization='full', verbose=0)
        # psd = torch.from_numpy(psd.flatten()).unsqueeze(0)
        # target_feature = torch.tensor(target_feature).view(1, 378)
        # loss_fn = nn.MSELoss()
        # loss = loss_fn(psd, target_feature)    
        loss = 0
        return loss

    def calculate_loss(eeg, target_feature, fs, selected_channel_idxes):    
        # selected_eeg = eeg[selected_channel_idxes, :]
        # psd, _ = psd_array_multitaper(selected_eeg, fs, adaptive=True, normalization='full', verbose=0)
        # psd = torch.from_numpy(psd.flatten()).unsqueeze(0)
        # target_feature = torch.tensor(target_feature).view(1, 378)
        # loss_fn = nn.MSELoss()
        # loss = loss_fn(psd, target_feature)
        loss = 0
        return loss

    def calculate_loss_clip_embed():
        loss = 0
        return loss

    def calculate_loss_clip_embed_image():
        loss = 0
        return loss

    def reward_function_from_eeg_path(eeg_path, target_feature, fs, selected_channel_idxes):
        eeg = np.load(eeg_path, allow_pickle=True)
        selected_eeg = eeg[selected_channel_idxes, :]
        psd, _ = psd_array_multitaper(selected_eeg, fs, adaptive=True, normalization='full', verbose=0)
        psd = torch.from_numpy(psd.flatten()).unsqueeze(0)
        return F.cosine_similarity(target_feature, psd).item()


    def load_psd_from_eeg(target_signal, fs, selected_channel_idxes):
        selected_target_signal = target_signal[selected_channel_idxes, :]
        psd_feature, _ = psd_array_multitaper(selected_target_signal, fs, adaptive=True, normalization='full', verbose=0)
        return torch.from_numpy(psd_feature.flatten()).unsqueeze(0)

    def reward_function(eeg, target_feature, fs, selected_channel_idxes):    
        selected_eeg = eeg[selected_channel_idxes, :]
        psd, _ = psd_array_multitaper(selected_eeg, fs, adaptive=True, normalization='full', verbose=0)
        psd = torch.from_numpy(psd.flatten()).unsqueeze(0)
        return F.cosine_similarity(target_feature, psd).item()



    def reward_function_clip_embed_image(pil_image, target_feature):
        """
        Generate EEG signals corresponding to an image and compute similarity with groundtruth.
        :param image: Image feature vector [1024]
        :param groundtruth_eeg: Groundtruth feature vector [1024]
        :return: Similarity between EEG signal and groundtruth
        """    
        tensor_images = [preprocess_train(pil_image)]    
        with torch.no_grad():
            img_embeds = vlmodel.encode_image(torch.stack(tensor_images).to(device))      

        similarity = torch.nn.functional.cosine_similarity(img_embeds.to(device), target_feature.to(device))

        similarity = (similarity + 1) / 2    
        # print(similarity)
        return similarity.item()

    def reward_function_clip_embed(eeg, eeg_model, target_feature, sub, dnn):
        """
        Generate EEG signals corresponding to an image and compute similarity with groundtruth.
        :param image: Image feature vector [1024]
        :param groundtruth_eeg: Groundtruth feature vector [1024]
        :return: Similarity between EEG signal and groundtruth
        """    
        eeg_feature = get_eeg_features(eeg_model, torch.tensor(eeg).unsqueeze(0), device, sub)    
        similarity = torch.nn.functional.cosine_similarity(eeg_feature.to(device), target_feature.to(device))
        # cos_sim = F.softmax(cos_sim)
        similarity = (similarity + 1) / 2

        # print(similarity)
        return similarity.item(), eeg_feature

    class HeuristicGenerator:
        def __init__(self, pipe, vlmodel, preprocess_train, device="cuda", num_inference_steps=8):
            self.pipe = pipe
            self.vlmodel = vlmodel
            self.preprocess_train = preprocess_train
            self.device = device

            # Hyperparameters
            self.batch_size = 32
            self.alpha = 80
            self.total_steps = 15
            self.max_inner_steps = 10
            self.num_inference_steps = num_inference_steps
            self.guidance_scale = 0.0
            self.dimension = 1024
            self.self_improvement_ratio = 0.5
            self.reward_scaling_factor = 100
            self.initial_step_size = 30
            self.decay_rate = 0.1
            self.generate_batch_size = 1
            self.save_per = 5

            # Initialize components
            self.pseudo_target_model = PseudoTargetModel(dimension=self.dimension, noise_level=1e-4).to(self.device)
            self.generator = torch.Generator(device=device).manual_seed(0)

            # Load IP adapter
            self.pipe.load_ip_adapter(
                "h94/IP-Adapter", subfolder="sdxl_models", 
                weight_name="ip-adapter_sdxl_vit-h.bin", 
                torch_dtype=torch.bfloat16)
            self.pipe.set_ip_adapter_scale(0.5)

        def reward_function_embed(self, embed1, embed2):
            """
            Compute reward based on cosine similarity between CLIP embeddings

            Args:
                embed1: First set of embeddings (batch_size, embedding_dim)
                embed2: Second set of embeddings (batch_size, embedding_dim)

            Returns:
                Normalized similarity scores in [0, 1] range
            """
            # Compute cosine similarity (range [-1, 1])
            cosine_sim = F.cosine_similarity(embed1, embed2, dim=1)

            # Normalize to [0, 1] range
            normalized_sim = (cosine_sim + 1) / 2

            return normalized_sim

        def latents_to_images(self, latents):
            shift_factor = self.pipe.vae.config.shift_factor if self.pipe.vae.config.shift_factor else 0.0
            latents = (latents / self.pipe.vae.config.scaling_factor) + shift_factor
            with torch.no_grad():
                images = self.pipe.vae.decode(latents, return_dict=False)[0]
            images = self.pipe.image_processor.postprocess(images.detach())
            return images

        def x_flatten(self, x):
            return einops.rearrange(x, '... C W H -> ... (C W H)', 
                                C=self.pipe.unet.config.in_channels, 
                                W=self.pipe.unet.config.sample_size, 
                                H=self.pipe.unet.config.sample_size)

        def x_unflatten(self, x):
            return einops.rearrange(x, '... (C W H) -> ... C W H', 
                                C=self.pipe.unet.config.in_channels, 
                                W=self.pipe.unet.config.sample_size, 
                                H=self.pipe.unet.config.sample_size)

        def get_norm(self, epsilon):
            return self.x_flatten(epsilon).norm(dim=-1)[:,:,None,None,None]

        def merge_images_grid(self, image_grid):
            rows = len(image_grid)
            cols = len(image_grid[0])
            img_width, img_height = image_grid[0][0].size
            merged_image = Image.new('RGB', (cols * img_width, rows * img_height))

            for row_idx, row in enumerate(image_grid):
                for col_idx, img in enumerate(row):
                    merged_image.paste(img, (col_idx * img_width, row_idx * img_height))

            return merged_image

        def generate(self, data_x, data_y, tar_image_embed, prompt='', save_path=None, start_embedding=None):
            # Add model data
            # print(f"data_x {data_x[0].shape}")
            # print(f"data_y {data_y}")

            # Initialize noise
            epsilon = torch.randn(self.num_inference_steps+1, self.generate_batch_size, 
                                self.pipe.unet.config.in_channels, 
                                self.pipe.unet.config.sample_size, 
                                self.pipe.unet.config.sample_size, 
                                device=self.device, generator=self.generator)

            epsilon_init = epsilon.clone()
            epsilon_init_norm = self.get_norm(epsilon_init)
            all_images = []

            img_save_dir = None
            if save_path is not None:
                img_save_dir = os.path.join(save_path, "generated_imgs")
                os.makedirs(img_save_dir, exist_ok=True)
            img_counter = 0

            # Initialize pseudo target
            if start_embedding is not None:
                pseudo_target = start_embedding.expand(self.generate_batch_size, self.dimension).to(self.device)
            else:
                pseudo_target = torch.randn(self.generate_batch_size, self.dimension, device=self.device, generator=self.generator)

            for step in range(self.total_steps):
                # Generate latents and images
                latents = self.pipe(
                    [prompt]*self.generate_batch_size,
                    ip_adapter_image_embeds=[pseudo_target.unsqueeze(0).type(torch.bfloat16).to(self.device)],
                    latents=epsilon[0].type(torch.bfloat16),
                    given_noise=epsilon[1:].type(torch.bfloat16),
                    output_type="latent",
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    eta=1.0,
                ).images

                images = self.latents_to_images(latents)         

                # Save generated images at each step
                if img_save_dir is not None:
                    for img in images:
                        img.save(os.path.join(img_save_dir, f"img_{img_counter:03d}.png"))
                        img_counter += 1

                data_x, data_y = self.pseudo_target_model.get_model_data()   
                if data_y.size(0) < 50: #w/o optimization 
                    return images

                image_inputs = torch.stack([self.preprocess_train(img) for img in images])

                with torch.no_grad():
                    image_features = self.vlmodel.encode_image(image_inputs.to(self.device)) 

                step_size = self.initial_step_size / (1 + self.decay_rate * step)
                pseudo_target, _ = self.pseudo_target_model.estimate_pseudo_target(image_features, step_size=step_size) #batchsize, hidden_dim

                if step % self.save_per == 0:
                    all_images.append(images)
                del latents, images, image_inputs, image_features
                torch.cuda.empty_cache()

            if plots_save_folder is not None:
                merged_image = self.merge_images_grid(all_images)
                merged_image.save(os.path.join(plots_save_folder, "merged.png"))

            return self.latents_to_images(self.pipe(
                    [prompt]*self.generate_batch_size,
                    ip_adapter_image_embeds=[pseudo_target.unsqueeze(0).type(torch.bfloat16).to(self.device)],
                    latents=epsilon[0].type(torch.bfloat16),
                    given_noise=epsilon[1:].type(torch.bfloat16),
                    output_type="latent",
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    eta=1.0,
                ).images)


    def fusion_image_to_images(Generator, img_embeds, rewards, device, scale, save_path=None):        
            # Randomly select two different indices
        idx1, idx2 = random.sample(range(len(img_embeds)), 2)
        # Get corresponding embedding vectors and add batch dimension.
        # Clone: indexing returns views, and the swap below would overwrite the parents in img_embeds
        embed1, embed2 = img_embeds[idx1].unsqueeze(0).clone(), img_embeds[idx2].unsqueeze(0).clone()
        embed_len = embed1.size(1)
        start_idx = random.randint(0, embed_len - scale - 1)
        end_idx = start_idx + scale
        temp = embed1[:, start_idx:end_idx].clone()
        embed1[:, start_idx:end_idx] = embed2[:, start_idx:end_idx]
        embed2[:, start_idx:end_idx] = temp
        # print(f"chosen_images {len(chosen_images)}")
        # print(f"rewards {len(rewards)}")
        generated_images = []        
        with torch.no_grad():         
            images = Generator.generate(img_embeds.to(device), torch.tensor(rewards).to(device), target_feature, prompt='', save_path=save_path, start_embedding=embed1)
            # image = generator.generate(embed1)
            generated_images.extend(images)
            # print(f"type(images) {type(images)}")
            images = Generator.generate(img_embeds.to(device), torch.tensor(rewards).to(device), target_feature, prompt='', save_path=save_path, start_embedding=embed2)
            # image = generator.generate(embed2)
            generated_images.extend(images)

        return generated_images


    def visualize_top_images(images, similarities, save_folder, iteration):
        """
        Display selected images sorted by similarity using matplotlib.
        :param image_paths: List of image paths
        :param similarities: List of similarity scores for each image
        """
        # Combine images and similarities, sort by similarity in descending order
        image_similarity_pairs = sorted(zip(images, similarities), key=lambda x: x[1], reverse=True)

        # Unzip sorted images and similarities
        sorted_images, sorted_similarities = zip(*image_similarity_pairs)

        # Plot images
        fig, axes = plt.subplots(1, len(sorted_images), figsize=(15, 5))
        for i, image in enumerate(sorted_images):
            axes[i].imshow(image)
            axes[i].axis('off')
            axes[i].set_title(f'Similarity: {sorted_similarities[i]:.4f}', fontsize=8)  # Display similarity
        plt.show()

        os.makedirs(save_folder, exist_ok=True)  # Create folder if it doesn't exist
        save_path = os.path.join(save_folder, f"visualization_iteration_{iteration}.png")
        fig.savefig(save_path, bbox_inches='tight', dpi=300)  # Save image file
        print(f"Visualization saved to {save_path}")

    processed_paths = set()

    history_cs = []
    history_eeg = []
    save_folder = save_path

    # CLIP features of the image pool: row i belongs to test_images_path[i]
    test_set_img_embeds = encode_image_pool(test_images_path, vlmodel, preprocess_train, device)
    # Ensure base directory exists
    os.makedirs(save_folder, exist_ok=True)
    
    # Create timestamp-based directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp_dir = os.path.join(save_folder, timestamp)
    os.makedirs(timestamp_dir, exist_ok=True)
    
    # Find existing experiment directories under the timestamp directory
    existing_exps = [d for d in os.listdir(timestamp_dir) if d.startswith('exp') and d[3:].isdigit()]
    if existing_exps:
        # Get the maximum experiment number
        max_num = max(int(exp[3:]) for exp in existing_exps)
        new_exp_num = max_num + 1
    else:
        # If no existing experiments, start from 1
        new_exp_num = 1
    # Create new experiment directory
    new_exp_dir = os.path.join(timestamp_dir, f'exp{new_exp_num}')
    os.makedirs(new_exp_dir, exist_ok=True)
    print(f"Created new experiment directory: {new_exp_dir}")
    plots_save_folder = f'{new_exp_dir}/plots'
    os.makedirs(plots_save_folder, exist_ok=True)

    Generator = HeuristicGenerator(pipe, vlmodel, preprocess_train, device=device, num_inference_steps=num_steps)

    def encode_images(images):
        with torch.no_grad():
            return vlmodel.encode_image(torch.stack([preprocess_train(i) for i in images]).to(device)).cpu()

    # Database of Algorithm 2: the pool images (index = position in test_images_path), then the generated images
    NUM_PARENTS = 4
    database = list(test_images_path)  # path of a pool image, PIL image of a generated one
    pool_index = {path: i for i, path in enumerate(test_images_path)}
    database_embeds = test_set_img_embeds
    value_table = ValueTable(test_set_img_embeds, alpha=alpha, beta=beta, top_k=top_k, standardize=standardize)
    evaluated = {}  # database index -> (reward, synthetic EEG)

    def load_images(indices):
        return [database[i] if i >= len(test_images_path) else Image.open(database[i]).convert("RGB") for i in indices]

    def evaluate(indices):
        """Rewards of images that were not evaluated before; they also become training data of the GP surrogate."""
        rewards = []
        for i, eeg in zip(indices, generate_eeg_from_image(encoding_model_path, load_images(indices), device)):
            reward, _ = reward_function_clip_embed(eeg, eeg_model, target_feature, sub, dnn)
            evaluated[i] = (reward, eeg)
            rewards.append(reward)
        Generator.pseudo_target_model.add_model_data(
            database_embeds[indices].to(device), (-torch.tensor(rewards) * Generator.reward_scaling_factor).to(device))

    for t in range(num_loops):
        print(f"Loop {t + 1}/{num_loops}")
        loop_save_dir = os.path.join(new_exp_dir, f'loop_{t+1}')
        os.makedirs(loop_save_dir, exist_ok=True)

        if t == 0:
            round_indices = random.sample(range(len(test_images_path)), 10)
            processed_paths.update(test_images_path[i] for i in round_indices)
            evaluate(round_indices)
        else:
            # Roulette-wheel selection of the parents: probabilities of Eq. (3), over the images evaluated so far
            parents = value_table.sample(NUM_PARENTS, candidates=sorted(evaluated))
            parent_embeds = database_embeds[parents]

            # 1. Crossover and generation
            generated_images = fusion_image_to_images(
                Generator, parent_embeds.to(device), [evaluated[i][0] for i in parents], device, 512,
                save_path=loop_save_dir)
            generated_embeds = encode_images(generated_images)
            children = value_table.extend(generated_embeds)
            database.extend(generated_images)
            database_embeds = torch.cat([database_embeds, generated_embeds])

            # 2. Novelty injection: one unused image from the 10 nearest neighbors of each parent
            neighbors = [pool_index[path] for path in sample_parent_neighbors(
                parent_embeds, test_set_img_embeds, test_images_path, processed_paths, top_k=10)]
            evaluate(children + neighbors)

            # 3. Elitist preservation: the parents stay in the image set of this round
            round_indices = children + neighbors + parents

        loop_sample_ten = load_images(round_indices)
        loop_reward_ten = [evaluated[i][0] for i in round_indices]
        loop_eeg_ten = [evaluated[i][1] for i in round_indices]

        # Value update, Eqs. (1) and (2)
        value_table.update(round_indices, loop_reward_ten)
        visualize_top_images(loop_sample_ten, loop_reward_ten, loop_save_dir, t)

        max_similarity = max(loop_reward_ten)
        max_index = loop_reward_ten.index(max_similarity)
        corresponding_eeg = loop_eeg_ten[max_index]  # Get corresponding EEG data

        if len(history_cs) == 0:
            history_cs.append(max_similarity)
            history_eeg.append(corresponding_eeg)  # Also record EEG data
        else:
            max_history = max(history_cs)
            if max_similarity > max_history:
                history_cs.append(max_similarity)
                history_eeg.append(corresponding_eeg)  # Record new EEG data
            else:
                history_cs.append(max_history)
                history_eeg.append(history_eeg[-1])  # Keep previous EEG data

        if len(history_cs) >= 2:
            if history_cs[-1] != history_cs[-2]:
                diff = abs(history_cs[-1] - history_cs[-2])
                print(history_cs[-1], history_cs[-2], diff)
                if diff <= 1e-4:
                    print("The difference is within 10e-4, stopping.")
                    break

    # The result is the evaluated image with the highest reward. The image with the highest score of the value table is
    # kept for comparison: the scores also spread to similar images, so its own reward is often lower
    best_index = value_table.best()[0]
    load_images([best_index])[0].save(os.path.join(new_exp_dir, "best_score.png"))
    load_images([max(evaluated, key=lambda i: evaluated[i][0])])[0].save(os.path.join(new_exp_dir, "best_reward.png"))
    print(f"evaluated images: {len(evaluated)} ({len(database) - len(test_images_path)} generated)")
    print(f"highest reward: {max(history_cs):.4f}, reward of the image with the highest score: {evaluated[best_index][0]:.4f}")

    plt.figure(figsize=(10, 5))
    plt.plot(history_cs, marker='o', markersize=3, label='Similarity')
    # plt.plot(history_cs, marker='o', markersize=5, label='Similarity')
    # plt.plot(history_loss, marker='x', markersize=3, label='Loss')
    plt.xlabel('Step')
    plt.ylabel('Value')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.legend() 
    path = os.path.join(save_path, 'similarities.jpg')
    plt.savefig(path)
    plt.show()

if __name__ == '__main__':
    for i in range(args.start, min(args.end, len(image_list))):
        main_loop(i, num_loops=args.num_loops, alpha=args.alpha, beta=args.beta, top_k=args.top_k,
                  standardize=not args.raw_scores)

