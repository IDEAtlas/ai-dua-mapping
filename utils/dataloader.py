import tensorflow as tf
import os
import rasterio
import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def normalize_s2(s2_data):
    """Normalize Sentinel-2 data to [0, 1] range"""
    if np.max(s2_data) > 3:
        s2_data = s2_data / 10000.0
    return np.clip(s2_data, 0, 1).astype(np.float32)


def normalize_modality(image_data, modality_name):
    """
    Apply modality-specific normalization.
    
    Args:
        image_data: numpy array of image
        modality_name: Name of modality (e.g., 'S2', 'BD')
    
    Returns:
        Normalized numpy array
    """
    if modality_name == 'S2':
        return normalize_s2(image_data)
    # For other modalities (BD, GHSL, etc.), return as-is
    # They are already normalized during preprocessing
    return image_data.astype(np.float32)


class FlexibleDataset(tf.keras.utils.Sequence):
    """
    Generic dataset that loads any combination of modalities specified in config.DATASET.
    
    Workflow:
    1. Take list of modalities (e.g., ['S2', 'BD'])
    2. Load only those modalities for each sample
    3. Return dict of modalities + reference label
    
    The sequence wrapper (GenericSequence) formats output based on model type.
    """
    
    def __init__(self, data_dir, dataset_modalities, target_size=128, **kwargs):
        """
        Initialize flexible dataset.
        
        Args:
            data_dir: Path to train/val/test directory
            dataset_modalities: List of modality names (e.g., ['S2', 'BD'])
            target_size: Patch size for resizing
        """
        super().__init__(**kwargs)
        self.data_dir = data_dir
        self.modalities = dataset_modalities  # e.g., ['S2', 'BD']
        self.target_size = target_size
        
        # Build file paths for each modality
        # Expects files named like: S2_patch_0.tif, BD_patch_0.tif, RF_patch_0.tif
        self.modality_paths = {}
        for mod in self.modalities:
            prefix = f"{mod}_"
            files = sorted([f for f in os.listdir(data_dir) if f.startswith(prefix)])
            if len(files) == 0:
                raise ValueError(f"No files found with prefix '{prefix}' in {data_dir}")
            self.modality_paths[mod] = [os.path.join(data_dir, f) for f in files]
        
        # Reference label files (same for all modalities)
        ref_files = sorted([f for f in os.listdir(data_dir) if f.startswith("RF_")])
        if len(ref_files) == 0:
            raise ValueError(f"No reference files (RF_*) found in {data_dir}")
        self.rf_paths = [os.path.join(data_dir, f) for f in ref_files]
        
        # Validate: all modalities should have same number of files as RF
        n_samples = len(self.rf_paths)
        for mod in self.modalities:
            n_mod = len(self.modality_paths[mod])
            if n_mod != n_samples:
                raise ValueError(
                    f"Modality '{mod}' has {n_mod} files, but RF has {n_samples} files. "
                    f"All modalities must have same number of samples."
                )
    
    def __len__(self):
        """Return number of samples in dataset"""
        return len(self.rf_paths)
    
    def __getitem__(self, idx):
        """
        Load and return a sample.
        
        Returns:
            (modality_dict, rf_mask) where:
            - modality_dict: {'S2': tensor, 'BD': tensor, ...}
            - rf_mask: One-hot encoded reference label (H, W, 3)
        """
        return self.load_sample(idx)
    
    def load_sample(self, idx):
        """
        Load all modalities and reference label for sample at index idx.
        
        Args:
            idx: Sample index
        
        Returns:
            (modality_dict, rf_mask) tuple
        """
        modality_dict = {}
        
        # Load each modality
        for mod in self.modalities:
            path = self.modality_paths[mod][idx]
            
            with rasterio.open(path) as src:
                image = src.read()  # (C, H, W)
                image = image.astype(np.float32)
                
                # Apply modality-specific normalization
                image = normalize_modality(image, mod)
                
                # Handle NaN values
                if np.isnan(image).any():
                    image = np.nan_to_num(image, nan=0.0)
                
                # Transpose from (C, H, W) to (H, W, C)
                image = np.transpose(image, [1, 2, 0])
                
                # Resize/crop/pad to target size
                image = tf.image.resize_with_crop_or_pad(image, self.target_size, self.target_size)
                
                modality_dict[mod] = image
        
        # Load reference label
        rf_path = self.rf_paths[idx]
        with rasterio.open(rf_path) as src:
            rf_mask = src.read()  # (1, H, W)
            rf_mask = rf_mask.astype(np.int32)
            
            # Handle NaN values
            if np.isnan(rf_mask).any():
                rf_mask = np.nan_to_num(rf_mask, nan=0.0)
            
            # Transpose to (H, W, 1)
            rf_mask = np.transpose(rf_mask, [1, 2, 0])
            
            # Resize to target size
            rf_mask = tf.image.resize_with_crop_or_pad(rf_mask, self.target_size, self.target_size)
            
            # Squeeze to (H, W) then one-hot encode to (H, W, 3)
            rf_mask = tf.squeeze(rf_mask, axis=-1)
            rf_mask = tf.one_hot(rf_mask, depth=3, dtype=tf.float32)
        
        return modality_dict, rf_mask
    
    def compute_class_weights(self):
        """
        Compute balanced class weights from all RF masks.
        
        Returns:
            (class_weight_dict, class_weight_list) tuple
        """
        all_labels = []
        
        # Collect all labels from all RF masks
        for rf_path in self.rf_paths:
            with rasterio.open(rf_path) as src:
                mask = src.read()  # (1, H, W)
                mask_flat = mask.flatten()
                all_labels.extend(mask_flat)
        
        # Compute balanced weights
        all_labels = np.array(all_labels)
        classes = np.unique(all_labels)
        class_weights = compute_class_weight(
            'balanced',
            classes=classes,
            y=all_labels
        )
        
        # Normalize to mean=1.0
        class_weights = class_weights / np.mean(class_weights)
        
        class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        class_weight_list = class_weights.tolist()
        
        return class_weight_dict, class_weight_list


class MBCNNDataset(tf.keras.utils.Sequence):
    """Dataset for MBCNN model - loads patches for training"""
    
    def __init__(self, data_dir, s2_prefix="S2_", bd_prefix="BD_", rf_prefix="RF_", target_size=128, **kwargs):
        super().__init__(**kwargs)
        self.data_dir = data_dir
        self.s2_prefix = s2_prefix
        self.bd_prefix = bd_prefix
        self.rf_prefix = rf_prefix
        self.target_size = target_size
        
        # Get all file pairs using S2 as reference
        self.s2_files = sorted([f for f in os.listdir(data_dir) if f.startswith(s2_prefix)])
        self.s2_paths = [os.path.join(data_dir, f) for f in self.s2_files]
        self.bd_paths = [os.path.join(data_dir, f.replace(s2_prefix, bd_prefix)) for f in self.s2_files]
        self.rf_paths = [os.path.join(data_dir, f.replace(s2_prefix, rf_prefix)) for f in self.s2_files]
        
    def __len__(self):
        """Return number of samples in dataset"""
        return len(self.s2_paths)
    
    def __getitem__(self, idx):
        """Load and return a sample with multiple inputs"""
        s2_path = self.s2_paths[idx]
        bd_path = self.bd_paths[idx]
        rf_path = self.rf_paths[idx]
        return self.load_multi_input(s2_path, bd_path, rf_path)
    
    def load_multi_input(self, s2_path, bd_path, rf_path):
        """Load S2, BD as inputs and RF as mask - reference preprocessing"""
        with rasterio.open(s2_path) as src:
            s2_image = src.read()  
            s2_image = s2_image.astype(np.float32)
            s2_image = normalize_s2(s2_image) 
            
            # Handle NaN values - replace with 0 (valid after normalization to [0,1])
            if np.isnan(s2_image).any():
                s2_image = np.nan_to_num(s2_image, nan=0.0)
            
            # Transpose to (H, W, 10) THEN convert to tensor
            s2_image = np.transpose(s2_image, [1, 2, 0])
            s2_image = tf.convert_to_tensor(s2_image, dtype=tf.float32)
        
        # Load Built-up Density (BD) - assuming 1 band
        with rasterio.open(bd_path) as src:
            bd_image = src.read()  # (1, H, W)
            bd_image = bd_image.astype(np.float32)
            # Handle NaN values
            if np.isnan(bd_image).any():
                bd_image = np.nan_to_num(bd_image, nan=0.0)
            bd_image = np.transpose(bd_image, [1, 2, 0])  # (H, W, 1)
            bd_image = tf.convert_to_tensor(bd_image, dtype=tf.float32)
        
        # Load Reference mask (RF)
        with rasterio.open(rf_path) as src:
            rf_mask = src.read()  # (1, H, W)
            rf_mask = rf_mask.astype(np.int32)
            rf_mask = np.transpose(rf_mask, [1, 2, 0])  # (H, W, 1)
            rf_mask = tf.convert_to_tensor(rf_mask, dtype=tf.int32)
        
        # Resize/Crop/Pad all to target size
        s2_image = tf.image.resize_with_crop_or_pad(s2_image, self.target_size, self.target_size)
        bd_image = tf.image.resize_with_crop_or_pad(bd_image, self.target_size, self.target_size)
        rf_mask = tf.image.resize_with_crop_or_pad(rf_mask, self.target_size, self.target_size)
        
        # One-hot encode RF mask
        rf_mask = tf.squeeze(rf_mask, axis=-1)
        rf_mask = tf.one_hot(rf_mask, depth=3, dtype=tf.float32)
        
        # Return as [input1, input2], output
        return [s2_image, bd_image], rf_mask
    
    def compute_class_weights(self):
        """
        Compute class weights for RF masks
        Returns: tuple (class_weight_dict, class_weight_list)
        """
        all_labels = []
        
        # Collect all labels from the RF masks
        for rf_path in self.rf_paths:
            with rasterio.open(rf_path) as src:
                mask = src.read()  # (1, H, W)
                mask_flat = mask.flatten()  # Flatten to 1D array
                all_labels.extend(mask_flat)
        
        # Convert to numpy array
        all_labels = np.array(all_labels)
        
        classes = np.unique(all_labels)
        class_weights = compute_class_weight(
            'balanced',
            classes=classes,
            y=all_labels
        )
        
        # Normalize to mean=1.0 to prevent loss inflation (per-sample weighting pattern)
        class_weights = class_weights / np.mean(class_weights)
        
        class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        class_weight_list = class_weights.tolist()
        
        return class_weight_dict, class_weight_list


def mbcnn_loader(dataset, batch_size=16, shuffle=True):
    """
    Return a Keras Sequence for proper compatibility with model.fit().
    This ensures correct data handling and fixes NaN issues in training.
    """
    class MBCNNSequence(tf.keras.utils.Sequence):
        def __init__(self, dataset, batch_size, shuffle=True, **kwargs):
            super().__init__(**kwargs)
            self.dataset = dataset
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.indices = np.arange(len(dataset))
            if self.shuffle:
                np.random.shuffle(self.indices)
        
        def __len__(self):
            """Return number of batches per epoch"""
            return int(np.ceil(len(self.dataset) / self.batch_size))
        
        def __getitem__(self, batch_idx):
            """Get a batch of data"""
            start_idx = batch_idx * self.batch_size
            end_idx = min((batch_idx + 1) * self.batch_size, len(self.dataset))
            batch_indices = self.indices[start_idx:end_idx]
            
            s2_batch = []
            bd_batch = []
            rf_batch = []
            
            for idx in batch_indices:
                (s2, bd), rf = self.dataset[int(idx)]
                s2_batch.append(s2)
                bd_batch.append(bd)
                rf_batch.append(rf)
            
            # Stack into batches
            s2_batch = tf.stack(s2_batch, axis=0)
            bd_batch = tf.stack(bd_batch, axis=0)
            rf_batch = tf.stack(rf_batch, axis=0)
            
            # Return as tuple of (inputs, targets) for model.fit()
            return (s2_batch, bd_batch), rf_batch
        
        def on_epoch_end(self):
            """Shuffle indices after each epoch"""
            if self.shuffle:
                np.random.shuffle(self.indices)
    
    return MBCNNSequence(dataset, batch_size, shuffle)


def generic_sequence(dataset, batch_size=16, shuffle=True, return_format='list'):
    """
    Generic sequence wrapper for FlexibleDataset.
    
    Handles batching and format conversion based on model type.
    
    Args:
        dataset: FlexibleDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle indices
        return_format: 'list' (for multi-branch models) or 'concatenated' (for single-input models)
                      - 'list': Returns [input1, input2, ...], rf_mask
                      - 'concatenated': Returns concat(input1, input2, ...), rf_mask
    
    Returns:
        GenericSequence instance (Keras Sequence)
    """
    class GenericSequence(tf.keras.utils.Sequence):
        def __init__(self, dataset, batch_size, shuffle=True, return_format='list', **kwargs):
            super().__init__(**kwargs)
            self.dataset = dataset
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.return_format = return_format
            self.modalities = dataset.modalities  # Get modality list from dataset
            self.indices = np.arange(len(dataset))
            if self.shuffle:
                np.random.shuffle(self.indices)
        
        def __len__(self):
            """Return number of batches per epoch"""
            return int(np.ceil(len(self.dataset) / self.batch_size))
        
        def __getitem__(self, batch_idx):
            """
            Get a batch of data.
            
            Returns format depends on self.return_format:
            - 'list': ([input1_batch, input2_batch, ...], labels_batch)
            - 'concatenated': (concat_batch, labels_batch)
            """
            start_idx = batch_idx * self.batch_size
            end_idx = min((batch_idx + 1) * self.batch_size, len(self.dataset))
            batch_indices = self.indices[start_idx:end_idx]
            
            # Collect batch data: {modality: [samples]}
            batch_modalities = {mod: [] for mod in self.modalities}
            batch_labels = []
            
            for idx in batch_indices:
                modality_dict, rf_mask = self.dataset[int(idx)]
                
                # Add each modality to its list
                for mod in self.modalities:
                    batch_modalities[mod].append(modality_dict[mod])
                
                batch_labels.append(rf_mask)
            
            # Stack each modality into tensor
            for mod in self.modalities:
                batch_modalities[mod] = tf.stack(batch_modalities[mod], axis=0)
            batch_labels = tf.stack(batch_labels, axis=0)
            
            # Format output based on model type
            if self.return_format == 'list':
                # Multi-branch models expect list of inputs
                inputs = [batch_modalities[mod] for mod in self.modalities]
                return inputs, batch_labels
            
            elif self.return_format == 'concatenated':
                # Single-input models expect concatenated tensor
                inputs = tf.concat([batch_modalities[mod] for mod in self.modalities], axis=-1)
                return inputs, batch_labels
            
            else:
                raise ValueError(f"Unknown return_format: {self.return_format}")
        
        def on_epoch_end(self):
            """Shuffle indices at end of epoch"""
            if self.shuffle:
                np.random.shuffle(self.indices)
    
    return GenericSequence(dataset, batch_size, shuffle, return_format)


def get_dataloader(data_dir, dataset_modalities, model_name, batch_size=16, 
                   shuffle=True, target_size=128):
    """
    Factory function: creates dataset and loader based on modalities and model type.
    
    This is the main interface for creating dataloaders in the new flexible architecture.
    
    Args:
        data_dir: Path to data directory (train/val/test)
        dataset_modalities: List of modalities to load from config.DATASET
        model_name: Model architecture name (determines input format)
        batch_size: Batch size
        shuffle: Whether to shuffle
        target_size: Patch size
    
    Returns:
        (dataset, loader) tuple where:
        - dataset: FlexibleDataset instance
        - loader: GenericSequence Keras sequence
    
    Raises:
        ValueError: If model_name is not recognized
    """
    # Create dataset
    dataset = FlexibleDataset(data_dir, dataset_modalities, target_size=target_size)
    
    # Determine input format based on model type
    # Multi-branch models: expect list of separate inputs (can accept 1+ modalities)
    # Flexible architecture - each modality gets separate branch/input
    # Uses different fusion strategies:
    #   - MB-CNN: separate branches with late fusion (concatenate at end)
    #   - Glavitu: multi-modal fusion block (FusionBlock)
    #   - DeepLab: early fusion (concatenate all inputs immediately)
    multi_branch_models = ['mbcnn', 'glavitu', 'deeplab']
    
    # Single-input models: each receives exactly ONE modality only
    # With DATASET: [S2] → receives (H,W,10)
    # With DATASET: [BD] → receives (H,W,1)
    # With DATASET: [S1] → receives (H,W,2)
    single_input_models = ['unet', 'lightunet', 'fcndk6', 'fpn', 'resunet']
    
    if model_name in multi_branch_models:
        return_format = 'list'
        # Multi-branch models are flexible - accept any number of modalities (1+)
        if len(dataset_modalities) < 1:
            raise ValueError(
                f"Multi-branch model '{model_name}' requires at least 1 modality, "
                f"got {len(dataset_modalities)}: {dataset_modalities}"
            )
    elif model_name in single_input_models:
        return_format = 'concatenated'
        # Single-input models require exactly 1 modality
        if len(dataset_modalities) != 1:
            raise ValueError(
                f"Single-input model '{model_name}' requires exactly 1 modality, "
                f"got {len(dataset_modalities)}: {dataset_modalities}"
            )
    else:
        raise ValueError(f"Model '{model_name}' not recognized in dataloader factory")
    
    # Create loader with appropriate format
    loader = generic_sequence(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        return_format=return_format
    )
    
    return dataset, loader
