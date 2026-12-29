"""PCA is performed on the DNN feature maps to reduce their dimensionality.
PCA is applied on either the feature maps of single DNN layers, or on the
appended feature maps of all layers.
Before applying PCA on the CORnet-S feature maps, run
'sort_feature_maps_cornet_s.py'.

Parameters
----------
dnn : str
	Used DNN among 'alexnet', 'resnet50', 'cornet_s', 'moco'.
pretrained : bool
	If True use the pretrained network feature maps, if False use the randomly
	initialized network feature maps.
layers : str
	Whether to use 'all' or 'single' layers.
n_components : int
	Number of DNN feature maps PCA components retained.
project_dir : str
	Directory of the project folder.

"""

import argparse
import hashlib
import json
import numpy as np
import os
from paths import PROJECT_DIR, str2bool
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from tqdm import tqdm


# =============================================================================
# Input arguments
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--dnn', default='alexnet', type=str)
parser.add_argument('--pretrained', default=True, type=str2bool)
parser.add_argument('--layers', default='all', type=str)
parser.add_argument('--n_components', default=3000, type=int)
parser.add_argument('--project_dir', default=PROJECT_DIR, type=str)
parser.add_argument('--quiet', action='store_true')
args = parser.parse_args()

print('>>> Apply PCA on the feature maps <<<')
print('\nInput arguments:')
for key, val in vars(args).items():
	print('{:16} {}'.format(key, val))

# Set random seed for reproducible results
seed = 20200220


def feature_files(directory):
	files = [name for name in os.listdir(directory) if name.endswith('.npy')]
	files.sort()
	return files


def sha256_file(path):
	digest = hashlib.sha256()
	with open(path, 'rb') as handle:
		for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
			digest.update(chunk)
	return digest.hexdigest()


# =============================================================================
# Apply PCA on the training images feature maps
# =============================================================================
# The standardization and PCA statistics computed on the training images feature
# maps are also applied to the test images feature maps and to the ILSVRC-2012
# images feature maps.

# Load the feature maps
feats = []
feats_all = []
fmaps_train = {}

# Set directory path based on DNN model
# if args.dnn == 'alexnet':
# 	base_dir = 'dnn_feature_maps_alexnet'
# elif args.dnn == 'resnet50':
# 	base_dir = 'dnn_feature_maps_resnet50'
# elif args.dnn == 'cornet_s':
# 	base_dir = 'dnn_feature_maps_cornet_s'
# elif args.dnn == 'moco':
# 	base_dir = 'dnn_feature_maps_moco'
# else:
# 	base_dir = 'dnn_feature_maps'

base_dir = f'dnn_feature_maps_{args.dnn}'


fmaps_dir = os.path.join(args.project_dir, base_dir,
	'full_feature_maps', args.dnn, 'pretrained-'+str(args.pretrained),
	'training_images')
fmaps_list = feature_files(fmaps_dir)
if len(fmaps_list) != 16540:
	raise ValueError(f'Expected 16,540 training feature files, got {len(fmaps_list)}')
print(f'Processing {len(fmaps_list)} training images...')
for f, fmaps in enumerate(tqdm(
		fmaps_list, desc='Loading training feature maps', disable=args.quiet)):
	fmaps_data = np.load(os.path.join(fmaps_dir, fmaps),
		allow_pickle=True).item()
	all_layers = fmaps_data.keys()
	if args.layers == 'all':
		layer_names = ['all_layers']
	elif args.layers == 'single':
		layer_names = all_layers
	for l, dnn_layer in enumerate(all_layers):
		if args.layers == 'all':
			if l == 0:
				feats = np.reshape(fmaps_data[dnn_layer], -1)
			else:
				feats = np.append(feats, np.reshape(fmaps_data[dnn_layer], -1))
		elif args.layers == 'single':
			if f == 0:
				feats.append([[np.reshape(fmaps_data[dnn_layer], -1)]])
			else:
				feats[l].append([np.reshape(fmaps_data[dnn_layer], -1)])
	if args.layers == 'all':
		feats_all.append(feats)
if args.layers == 'all':
	fmaps_train[layer_names[0]] = np.asarray(feats_all)
elif args.layers == 'single':
	for l, dnn_layer in enumerate(layer_names):
		fmaps_train[dnn_layer] = np.squeeze(np.asarray(feats[l]))

# Standardize the data
scaler = []
print('Standardizing and fitting PCA on training data...')
for l, dnn_layer in enumerate(tqdm(
		layer_names, desc='Processing layers', disable=args.quiet)):
	scaler.append(StandardScaler())
	scaler[l].fit(fmaps_train[dnn_layer])
	fmaps_train[dnn_layer] = scaler[l].transform(fmaps_train[dnn_layer])

# Apply PCA
pca = []
for l, dnn_layer in enumerate(tqdm(
		layer_names, desc='Applying PCA', disable=args.quiet)):
	pca.append(KernelPCA(n_components=args.n_components, kernel='poly',
		degree=4, random_state=seed))
	pca[l].fit(fmaps_train[dnn_layer])
	fmaps_train[dnn_layer] = pca[l].transform(fmaps_train[dnn_layer])

# Save the downsampled feature maps
save_dir = os.path.join(args.project_dir, base_dir,
	'pca_feature_maps', args.dnn, 'pretrained-'+str(args.pretrained), 'layers-'+
	args.layers)
file_name = 'pca_feature_maps_training'
if os.path.isdir(save_dir) == False:
	os.makedirs(save_dir)
print(f'Saving training PCA features to: {save_dir}')
train_output_path = os.path.join(save_dir, file_name + '.npy')
np.save(os.path.join(save_dir, file_name), fmaps_train)
train_shapes = {key: list(value.shape) for key, value in fmaps_train.items()}
del fmaps_train


# =============================================================================
# Apply PCA on the test images feature maps
# =============================================================================
# Load the feature maps
feats = []
feats_all = []
fmaps_test = {}
fmaps_dir = os.path.join(args.project_dir, base_dir,
	'full_feature_maps', args.dnn, 'pretrained-'+str(args.pretrained),
	'test_images')
fmaps_list = feature_files(fmaps_dir)
if len(fmaps_list) != 200:
	raise ValueError(f'Expected 200 test feature files, got {len(fmaps_list)}')
print(f'Processing {len(fmaps_list)} test images...')
for f, fmaps in enumerate(tqdm(
		fmaps_list, desc='Loading test feature maps', disable=args.quiet)):
	fmaps_data = np.load(os.path.join(fmaps_dir, fmaps),
		allow_pickle=True).item()
	all_layers = fmaps_data.keys()
	if args.layers == 'all':
		layer_names = ['all_layers']
	elif args.layers == 'single':
		layer_names = all_layers
	for l, dnn_layer in enumerate(all_layers):
		if args.layers == 'all':
			if l == 0:
				feats = np.reshape(fmaps_data[dnn_layer], -1)
			else:
				feats = np.append(feats, np.reshape(fmaps_data[dnn_layer], -1))
		elif args.layers == 'single':
			if f == 0:
				feats.append([[np.reshape(fmaps_data[dnn_layer], -1)]])
			else:
				feats[l].append([np.reshape(fmaps_data[dnn_layer], -1)])
	if args.layers == 'all':
		feats_all.append(feats)
if args.layers == 'all':
	fmaps_test[layer_names[0]] = np.asarray(feats_all)
elif args.layers == 'single':
	for l, dnn_layer in enumerate(layer_names):
		fmaps_test[dnn_layer] = np.squeeze(np.asarray(feats[l]))

# Standardize the data
print('Applying standardization and PCA to test data...')
for l, dnn_layer in enumerate(tqdm(
		layer_names, desc='Processing test layers', disable=args.quiet)):
	fmaps_test[dnn_layer] = scaler[l].transform(fmaps_test[dnn_layer])

# Apply PCA
for l, dnn_layer in enumerate(tqdm(
		layer_names, desc='Applying PCA to test', disable=args.quiet)):
	fmaps_test[dnn_layer] = pca[l].transform(fmaps_test[dnn_layer])

# Save the downsampled feature maps
file_name = 'pca_feature_maps_test'
print(f'Saving test PCA features to: {save_dir}')
test_output_path = os.path.join(save_dir, file_name + '.npy')
np.save(os.path.join(save_dir, file_name), fmaps_test)
test_shapes = {key: list(value.shape) for key, value in fmaps_test.items()}
del fmaps_test

order_manifests = {}
for split in ('training_images', 'test_images'):
	manifest_path = os.path.join(
		args.project_dir, base_dir, 'full_feature_maps', args.dnn,
		'pretrained-' + str(args.pretrained), split, 'image_order_manifest.json')
	if not os.path.isfile(manifest_path):
		raise FileNotFoundError(f'Missing extraction order manifest: {manifest_path}')
	with open(manifest_path) as handle:
		order_manifests[split] = json.load(handle)

pca_manifest = {
	'dnn': args.dnn,
	'pretrained': args.pretrained,
	'layers': args.layers,
	'standard_scaler': True,
	'kernel_pca': {
		'kernel': 'poly',
		'degree': 4,
		'n_components': args.n_components,
		'random_state': seed,
	},
	'training_shape': train_shapes,
	'test_shape': test_shapes,
	'training_sha256': sha256_file(train_output_path),
	'test_sha256': sha256_file(test_output_path),
	'training_image_order_sha256': order_manifests['training_images']['image_order_sha256'],
	'test_image_order_sha256': order_manifests['test_images']['image_order_sha256'],
	'checkpoint_sha256': order_manifests['training_images']['checkpoint_sha256'],
}
with open(os.path.join(save_dir, 'pca_feature_manifest.json'), 'w') as handle:
	json.dump(pca_manifest, handle, indent=2)


# # =============================================================================
# # Apply PCA on the ILSVRC-2012 validation images feature maps
# # =============================================================================
# # PCA is applied to partitions of 10k images feature maps for memory efficiency.

# # Load the feature maps
# n_img_part = 10000
# fmaps_dir = os.path.join(args.project_dir, base_dir,
# 	'full_feature_maps', args.dnn, 'pretrained-'+str(args.pretrained),
# 	'ILSVRC2012_img_val')

# # Check if ILSVRC-2012 validation directory exists
# if not os.path.exists(fmaps_dir):
# 	print(f'Warning: ILSVRC-2012 validation directory not found: {fmaps_dir}')
# 	print('Skipping ILSVRC-2012 validation processing...')
# else:
# 	fmaps_list = os.listdir(fmaps_dir)
# 	fmaps_list = os.listdir(fmaps_dir)
# 	fmaps_list.sort()
# 	fmaps_ilsvrc2012_val = {}
# 	print(f'Processing {len(fmaps_list)} ILSVRC-2012 validation images in partitions of {n_img_part}...')
# 	for p in tqdm(range(0, len(fmaps_list), n_img_part), desc='Processing validation partitions'):
# 		feats = []
# 		feats_all = []
# 		fmaps_part = {}
# 		for f, fmaps in enumerate(tqdm(fmaps_list[p:p+n_img_part], desc=f'Loading partition {p//n_img_part + 1}', leave=False)):
# 			fmaps_data = np.load(os.path.join(fmaps_dir, fmaps),
# 				allow_pickle=True).item()
# 			for l, dnn_layer in enumerate(all_layers):
# 				if args.layers == 'all':
# 					if l == 0:
# 						feats = np.reshape(fmaps_data[dnn_layer], -1)
# 					else:
# 						feats = np.append(feats, np.reshape(fmaps_data[dnn_layer],
# 							-1))
# 				elif args.layers == 'single':
# 					if f == 0:
# 						feats.append([[np.reshape(fmaps_data[dnn_layer], -1)]])
# 					else:
# 						feats[l].append([np.reshape(fmaps_data[dnn_layer], -1)])
# 			if args.layers == 'all':
# 				feats_all.append(feats)
# 		if args.layers == 'all':
# 			fmaps_part[layer_names[0]] = np.asarray(feats_all)
# 		elif args.layers == 'single':
# 			for l, dnn_layer in enumerate(layer_names):
# 				fmaps_part[dnn_layer] = np.squeeze(np.asarray(feats[l]))

# 		# Standardize the data
# 		for l, dnn_layer in enumerate(layer_names):
# 			fmaps_part[dnn_layer] = scaler[l].transform(fmaps_part[dnn_layer])

# 		# Apply PCA
# 		for l, dnn_layer in enumerate(layer_names):
# 			if p == 0:
# 				fmaps_ilsvrc2012_val[dnn_layer] = pca[l].transform(
# 					fmaps_part[dnn_layer])
# 			else:
# 				fmaps_ilsvrc2012_val[dnn_layer] = np.append(
# 					fmaps_ilsvrc2012_val[dnn_layer], pca[l].transform(
# 					fmaps_part[dnn_layer]), 0)

# 	# Save the downsampled feature maps
# 	file_name = 'pca_feature_maps_ilsvrc2012_val'
# 	print(f'Saving ILSVRC-2012 validation PCA features to: {save_dir}')
# 	np.save(os.path.join(save_dir, file_name), fmaps_ilsvrc2012_val)
# 	del fmaps_ilsvrc2012_val


# =============================================================================
# Apply PCA on the ILSVRC-2012 test images feature maps
# =============================================================================
# PCA is applied to partitions of 10k images feature maps for memory efficiency.

# # Load the feature maps
# fmaps_dir = os.path.join(args.project_dir, base_dir,
# 	'full_feature_maps', args.dnn, 'pretrained-'+str(args.pretrained),
# 	'ILSVRC2012_img_test_v10102019')

# # Check if ILSVRC-2012 test directory exists
# if not os.path.exists(fmaps_dir):
# 	print(f'Warning: ILSVRC-2012 test directory not found: {fmaps_dir}')
# 	print('Skipping ILSVRC-2012 test processing...')
# 	print('PCA processing completed successfully!')
# else:
# 	fmaps_list = os.listdir(fmaps_dir)
# 	fmaps_list = os.listdir(fmaps_dir)
# 	fmaps_list.sort()
# 	fmaps_ilsvrc2012_test = {}
# 	print(f'Processing {len(fmaps_list)} ILSVRC-2012 test images in partitions of {n_img_part}...')
# 	for p in tqdm(range(0, len(fmaps_list), n_img_part), desc='Processing test partitions'):
# 		feats = []
# 		feats_all = []
# 		fmaps_part = {}
# 		for f, fmaps in enumerate(tqdm(fmaps_list[p:p+n_img_part], desc=f'Loading test partition {p//n_img_part + 1}', leave=False)):
# 			fmaps_data = np.load(os.path.join(fmaps_dir, fmaps),
# 				allow_pickle=True).item()
# 			for l, dnn_layer in enumerate(all_layers):
# 				if args.layers == 'all':
# 					if l == 0:
# 						feats = np.reshape(fmaps_data[dnn_layer], -1)
# 					else:
# 						feats = np.append(feats, np.reshape(fmaps_data[dnn_layer],
# 							-1))
# 				elif args.layers == 'single':
# 					if f == 0:
# 						feats.append([[np.reshape(fmaps_data[dnn_layer], -1)]])
# 					else:
# 						feats[l].append([np.reshape(fmaps_data[dnn_layer], -1)])
# 			if args.layers == 'all':
# 				feats_all.append(feats)
# 		if args.layers == 'all':
# 			fmaps_part[layer_names[0]] = np.asarray(feats_all)
# 		elif args.layers == 'single':
# 			for l, dnn_layer in enumerate(layer_names):
# 				fmaps_part[dnn_layer] = np.squeeze(np.asarray(feats[l]))

# 		# Standardize the data
# 		for l, dnn_layer in enumerate(layer_names):
# 			fmaps_part[dnn_layer] = scaler[l].transform(fmaps_part[dnn_layer])

# 		# Apply PCA
# 		for l, dnn_layer in enumerate(layer_names):
# 			if p == 0:
# 				fmaps_ilsvrc2012_test[dnn_layer] = pca[l].transform(
# 					fmaps_part[dnn_layer])
# 			else:
# 				fmaps_ilsvrc2012_test[dnn_layer] = np.append(
# 					fmaps_ilsvrc2012_test[dnn_layer], pca[l].transform(
# 					fmaps_part[dnn_layer]), 0)

# 	# Save the downsampled feature maps
# 	file_name = 'pca_feature_maps_ilsvrc2012_test'
# 	print(f'Saving ILSVRC-2012 test PCA features to: {save_dir}')
# 	print('PCA processing completed successfully!')
# 	np.save(os.path.join(save_dir, file_name), fmaps_ilsvrc2012_test)
