def load_images(args, idx_val):
	"""Load and preprocess the training, validation and test images.

	Parameters
	----------
	args : Namespace
		Input arguments.
	idx_val : bool
		Indices of the validation images.

	Returns
	-------
	X_train : list of tensor
		Training images.
	X_val : list of tensor
		Validation images.
	X_test : list of tensor
		Test images.

	"""

	import os
	from torchvision import transforms
	from tqdm import tqdm
	from PIL import Image
	from encoding_config import IMAGE_SET_DIR

	### Define the image preprocesing ###
	preprocess = transforms.Compose([
		transforms.Resize((224,224)),
		transforms.ToTensor(),
		transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
	])

	### Load and preprocess the training and validation images ###
	img_dirs = os.path.join(IMAGE_SET_DIR, 'training_images')
	image_list = []
	for root, dirs, files in os.walk(img_dirs):
		for file in files:
			if file.endswith(".jpg"):
				image_list.append(os.path.join(root,file))
	image_list.sort()
	X_train = []
	X_val = []
	for i, image in enumerate(tqdm(image_list)):
		img = Image.open(image).convert('RGB')
		img = preprocess(img)
		if idx_val[i] == True:
			X_val.append(img)
		else:
			X_train.append(img)

	### Load and preprocess the test images ###
	img_dirs = os.path.join(IMAGE_SET_DIR, 'test_images')
	image_list = []
	for root, dirs, files in os.walk(img_dirs):
		for file in files:
			if file.endswith(".jpg"):
				image_list.append(os.path.join(root,file))
	image_list.sort()
	X_test = []
	for image in tqdm(image_list):
		img = Image.open(image).convert('RGB')
		img = preprocess(img)
		X_test.append(img)

	### Output ###
	return X_train, X_val, X_test


def load_eeg_data(args, idx_val):
	"""Load the EEG training and test data.

	Parameters
	----------
	args : Namespace
		Input arguments.
	idx_val : bool
		Indices of the validation images.

	Returns
	-------
	y_train : tensor
		Training EEG data.
	y_val : tensor
		Validation EEG data.
	y_test : tensor
		Test EEG data.
	ch_names : list of str
		EEG channel names.
	times : float
		EEG time points.

	"""

	import os
	import numpy as np
	import torch
	from encoding_config import (
		BRAIN_REGIONS,
		EEG_DATA_DIR,
		align_eeg_times_to_tensor,
		load_npy_dict,
	)

	# Same order as before, which existing checkpoints and the closed-loop code use.
	selected_channels = BRAIN_REGIONS['occipital_parietal']
	### Load the EEG training data ###
	data_dir = os.path.join(EEG_DATA_DIR, 'sub-'+format(args.sub,'02'))
	training_file = 'preprocessed_eeg_training.npy'
	test_file = 'preprocessed_eeg_test.npy'
	training_path = os.path.realpath(os.path.join(data_dir, training_file))
	test_path = os.path.realpath(os.path.join(data_dir, test_file))
	if training_path == test_path:
		raise RuntimeError('Training and test EEG paths resolve to the same file')
	data = load_npy_dict(training_path)
	y_train = data['preprocessed_eeg_data']
	if y_train.shape != (16540, 4, 63, 250):
		raise ValueError(f'Unexpected training EEG shape: {y_train.shape}')
	ch_names = list(data['ch_names'])
	selected_indices = [ch_names.index(ch) for ch in selected_channels if ch in ch_names]
	if len(selected_indices) != 17:
		raise ValueError(f'Expected 17 posterior channels, found {len(selected_indices)}')
	y_train = data['preprocessed_eeg_data'][:, :, selected_indices, :]
	print(f"train: {y_train.shape}")
	times = align_eeg_times_to_tensor(data['times'], y_train.shape[-1])

	# Average across repetitions
	y_train = np.mean(y_train, 1)
	# Extract the validation data
	y_val = y_train[idx_val]
	y_train = np.delete(y_train, idx_val, 0)
	# Convert to float32 and tensor (for DNN training with Pytorch)
	y_train = torch.tensor(np.float32(y_train))
	y_val = torch.tensor(np.float32(y_val))

	### Load the EEG test data ###
	data = load_npy_dict(test_path)
	if data['preprocessed_eeg_data'].shape != (200, 80, 63, 250):
		raise ValueError(
			f"Unexpected test EEG shape: {data['preprocessed_eeg_data'].shape}")
	y_test = data['preprocessed_eeg_data'][:, :, selected_indices, :]
	test_times = align_eeg_times_to_tensor(data['times'], y_test.shape[-1])
	if not np.array_equal(times, test_times):
		raise ValueError('Training and test EEG time axes differ after alignment')
	print(f"Test EEG channel data shape: {y_test.shape}")
	# Average across repetitions
	y_test = np.mean(y_test, 1)
	# Convert to float32 and tensor (for DNN training with Pytorch)
	y_test = torch.tensor(np.float32(y_test))

	### Output ###
	return y_train, y_val, y_test, selected_channels, times


def create_dataloader(args, time_point, g_cpu, X_train, X_val, X_test, y_train,
	y_val, y_test):
	"""Put the training, validation and test data into a PyTorch-compatible
	Dataloader format.

	Parameters
	----------
	args : Namespace
		Input arguments.
	time_point : int
		Modeled EEG time point.
	g_cpu : torch.Generator
		Generator object for DataLoader random batching.
	X_train : list of tensor
		Training images.
	X_val : list of tensor
		Validation images.
	X_test : list of tensor
		Test images.
	y_train : float
		Training EEG data.
	y_val : float
		Validation EEG data.
	y_test : float
		Test EEG data.

	Returns
	----------
	train_dl : Dataloader
		Training Dataloader.
	val_dl : Dataloader
		Validation Dataloader.
	test_dl : Dataloader
		Test Dataloader.

	"""

	import torch
	from torch.utils.data import Dataset
	from torch.utils.data import DataLoader

	### Dataset class ###
	class EegDataset(Dataset):
		def __init__(self, X, y, modeled_time_points, time, transform=None,
			target_transform=None):
			self.modeled_time_points = modeled_time_points
			self.time = time
			self.X = X
			if self.modeled_time_points == 'single':
				self.y = y[:,:,self.time]
			elif self.modeled_time_points == 'all':
				self.y = torch.reshape(y, (y.shape[0],-1))
			self.transform = transform
			self.target_transform = target_transform

		def __len__(self):
			return len(self.y)

		def __getitem__(self, idx):
			image = self.X[idx]
			target = self.y[idx]
			if self.transform:
				image = self.transform(image)
			if self.target_transform:
				target = self.target_transform(target)
			return image, target

	### Convert the data to PyTorch's Dataset format ###
	train_ds = EegDataset(X_train, y_train, args.modeled_time_points,
		time_point)
	val_ds = EegDataset(X_val, y_val, args.modeled_time_points, time_point)
	test_ds = EegDataset(X_test, y_test, args.modeled_time_points, time_point)

	### Convert the Datasets to PyTorch's Dataloader format ###
	train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
		generator=g_cpu)
	val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
	test_dl = DataLoader(test_ds, batch_size=test_ds.__len__(), shuffle=False)

	### Output ###
	return train_dl, val_dl, test_dl
