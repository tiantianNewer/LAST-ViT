"""
CUB-200-2011 Dataset DataLoader
Loads images with bounding box annotations, keeping only single-object samples.
"""

import os
from collections import namedtuple
from typing import Dict, List, Tuple, Optional
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


# Lightweight entry compatible with visualize_patch_score_distribution.SampleEntry
CUBBBoxEntry = namedtuple('CUBBBoxEntry', ['image_path', 'image_name', 'bbox'])


class CUBDataset(Dataset):
    """
    CUB-200-2011 dataset with lazy loading and bbox annotations expected by
    evaluate_patch_hit.py.

    Filters to single-object images with bbox area < 25% of image area.
    Bounding boxes are in (x, y, width, height) format in the source file
    and are converted to (xmin, ymin, xmax, ymax) internally.

    Args:
        root_dir: Root directory containing CUB_200_2011 (images, annotations).
        is_train: Whether to use the training split (default True).
        transform: Image preprocessing pipeline.
        return_bbox: Whether to return bbox annotations.
        filter_bbox: Whether to filter for single-object images with small bboxes.
        mask_dir: Optional directory for SAM2 masks.
        return_mask: Whether to return SAM2 masks (requires mask_dir).
    """

    def __init__(
        self,
        root_dir: str,
        transform: transforms.Compose,
        is_train: bool = True,
        return_bbox: bool = True,
        filter_bbox: bool = True,
        mask_dir: Optional[str] = None,
        return_mask: bool = False
    ):
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "CUB_200_2011" / "images"
        self.is_train = is_train
        self.return_bbox = return_bbox
        self.transform = transform
        self.filter_bbox = filter_bbox
        self.mask_dir = Path(mask_dir) if mask_dir is not None else None
        self.return_mask = return_mask and self.mask_dir is not None

        # Lightweight index: [{image_id, rel_path, class_id, bbox}, ...]
        self.image_list = []

        self._parse_annotations()
        print(f"Loaded {len(self.image_list)} CUB {'train' if is_train else 'test'} image indices.")

        if self.filter_bbox: # CUB only has single-object images
            self._filter_bbox_lt_25()

    def _parse_annotations(self):
        """Parse CUB annotation files into a lightweight image index."""
        # Parse bounding boxes: image_id -> (x, y, width, height)
        bbox_map = {}
        bbox_file = self.root_dir / "CUB_200_2011" / "bounding_boxes.txt"
        with open(bbox_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                img_id = int(parts[0])
                x, y, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                # Convert (x, y, w, h) to (xmin, ymin, xmax, ymax)
                bbox_map[img_id] = {
                    'xmin': x, 'ymin': y,
                    'xmax': x + w, 'ymax': y + h
                }

        # Parse image paths: image_id -> relative path
        path_map = {}
        images_file = self.root_dir / "CUB_200_2011" / "images.txt"
        with open(images_file, 'r') as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                img_id = int(parts[0])
                path_map[img_id] = parts[1]

        # Parse class labels: image_id -> class_id (1-indexed)
        label_map = {}
        labels_file = self.root_dir / "CUB_200_2011" / "image_class_labels.txt"
        with open(labels_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                img_id = int(parts[0])
                label_map[img_id] = int(parts[1])  # keep 1-indexed, convert to 0-indexed on use

        # Parse train/test split: image_id -> is_training (1=train, 0=test)
        split_map = {}
        split_file = self.root_dir / "CUB_200_2011" / "train_test_split.txt"
        with open(split_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                img_id = int(parts[0])
                split_map[img_id] = int(parts[1]) == 1

        # Build the image list for the requested split
        target_split = self.is_train
        for img_id in sorted(path_map.keys()):
            if split_map.get(img_id, False) != target_split:
                continue
            self.image_list.append({
                'image_id': img_id,
                'rel_path': path_map[img_id],
                'class_id': label_map[img_id] - 1,  # convert to 0-indexed
                'bbox': bbox_map[img_id]
            })

    def _get_bbox_area(self, bbox: dict) -> float:
        """Compute bbox area."""
        w = bbox['xmax'] - bbox['xmin']
        h = bbox['ymax'] - bbox['ymin']
        return w * h

    def _filter_bbox_lt_25(self):
        """Keep only images with bbox area < 25% of image area."""
        print("Filtering for single-object images with small bboxes...")
        filtered_list = []

        for item in self.image_list:
            bbox = item['bbox']
            bbox_area = self._get_bbox_area(bbox)
            img_path = self.image_dir / item['rel_path']
            with Image.open(img_path) as img:
                img_area = img.size[0] * img.size[1]
            if bbox_area < img_area * 0.25:
                filtered_list.append(item)

        original_count = len(self.image_list)
        self.image_list = filtered_list
        print(f"Filtered: {original_count} -> {len(self.image_list)} images "
              f"(single object + bbox < 25% image area).")

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, idx: int) -> Dict:
        """
        Retrieve a single sample (lazy: image is read here).

        Returns:
            Dictionary with keys: image, class_id, image_path, and optionally
            bbox, bbox_name, difficult, truncated, image_width, image_height,
            mask, original_mask.
        """
        item = self.image_list[idx]
        rel_path = item['rel_path']
        class_id = item['class_id']
        bbox_dict = item['bbox']

        image_path = self.image_dir / rel_path
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        original_image = Image.open(image_path).convert('RGB')
        orig_w, orig_h = original_image.size
        image = self.transform(original_image)

        result = {
            'image': image,
            'class_id': class_id,
            'image_path': str(image_path)
        }

        if self.return_bbox:
            bbox = [
                bbox_dict['xmin'], bbox_dict['ymin'],
                bbox_dict['xmax'], bbox_dict['ymax']
            ]
            result['bbox'] = torch.tensor(bbox, dtype=torch.float32)
            result['bbox_name'] = ''       # CUB has no object name per bbox
            result['difficult'] = 0        # CUB has no difficulty flag
            result['truncated'] = 0        # CUB has no truncation flag
            result['image_width'] = orig_w
            result['image_height'] = orig_h

        if self.return_mask:
            # Use image filename (without extension) + .npy for mask lookup
            image_stem = Path(rel_path).stem
            mask_name = image_stem + '.npy'
            mask_path = self.mask_dir / mask_name

            if mask_path.exists():
                original_mask = np.load(mask_path)
                mask_pil = Image.fromarray(original_mask * 255)

                for t in self.transform.transforms:
                    if isinstance(t, transforms.Resize):
                        mask_pil = transforms.functional.resize(
                            mask_pil, t.size,
                            interpolation=transforms.InterpolationMode.NEAREST
                        )
                    elif isinstance(t, transforms.CenterCrop):
                        mask_pil = transforms.functional.center_crop(mask_pil, t.size)

                mask = torch.from_numpy(np.array(mask_pil)).float() / 255.0
                mask = (mask > 0.5).float()

                result['mask'] = mask
                result['original_mask'] = torch.from_numpy(original_mask).float()
            else:
                print(f"Warning: Mask not found for {rel_path}, returning zero mask")
                if hasattr(image, 'shape'):
                    mask_h, mask_w = image.shape[-2:]
                    result['mask'] = torch.zeros((mask_h, mask_w), dtype=torch.float32)
                else:
                    result['mask'] = torch.zeros((224, 224), dtype=torch.float32)

                result['original_mask'] = torch.zeros((orig_h, orig_w), dtype=torch.float32)

        return result


class CUBBBoxDataset(CUBDataset):
    """
    CUBDataset wrapper that exposes the interface expected by
    visualize_patch_score_distribution.py's collect_distributions().

    Adds ``image_name`` to __getitem__ results and provides
    ``get_samples_by_name()`` for mask resolution, compatible
    with the SampleEntry contract used by the visualization script.

    Args:
        Same as CUBDataset.
    """

    def __getitem__(self, idx: int) -> Dict:
        result = super().__getitem__(idx)
        item = self.image_list[idx]
        result['image_name'] = Path(item['rel_path']).name
        return result

    def get_samples_by_name(self) -> Dict[str, CUBBBoxEntry]:
        """Build the samples_by_name dict expected by collect_distributions()."""
        samples = {}
        for item in self.image_list:
            image_name = Path(item['rel_path']).name
            image_path = self.image_dir / item['rel_path']
            bbox_dict = item['bbox']
            bbox = (bbox_dict['xmin'], bbox_dict['ymin'],
                    bbox_dict['xmax'], bbox_dict['ymax'])
            samples[image_name] = CUBBBoxEntry(
                image_path=image_path,
                image_name=image_name,
                bbox=bbox,
            )
        return samples


def collate_fn_with_masks(batch):
    """
    Custom collate function for variable-sized original masks.

    Stacks fixed-size fields into tensors; keeps variable-size masks as lists.
    """
    result = {}

    # Stackable fields
    if 'image' in batch[0]:
        result['image'] = torch.stack([item['image'] for item in batch])
    if 'class_id' in batch[0]:
        result['class_id'] = torch.tensor([item['class_id'] for item in batch])
    if 'bbox' in batch[0]:
        result['bbox'] = torch.stack([item['bbox'] for item in batch])
    if 'difficult' in batch[0]:
        result['difficult'] = torch.tensor([item['difficult'] for item in batch])
    if 'truncated' in batch[0]:
        result['truncated'] = torch.tensor([item['truncated'] for item in batch])
    if 'image_width' in batch[0]:
        result['image_width'] = torch.tensor([item['image_width'] for item in batch])
    if 'image_height' in batch[0]:
        result['image_height'] = torch.tensor([item['image_height'] for item in batch])

    # Masks: transformed masks share the same size -> stack; original masks vary -> list
    if 'mask' in batch[0]:
        result['mask'] = torch.stack([item['mask'] for item in batch])

    # List fields
    if 'image_path' in batch[0]:
        result['image_path'] = [item['image_path'] for item in batch]
    if 'bbox_name' in batch[0]:
        result['bbox_name'] = [item['bbox_name'] for item in batch]
    if 'original_mask' in batch[0]:
        result['original_mask'] = [item['original_mask'] for item in batch]

    return result


def get_cub_dataloader(
    root_dir: str,
    transform: transforms.Compose,
    batch_size: int = 32,
    num_workers: int = 4,
    is_train: bool = True,
    return_bbox: bool = True,
    filter_bbox: bool = True,
    shuffle: bool = False,
    mask_dir: Optional[str] = None,
    return_mask: bool = False
) -> DataLoader:
    """
    Create a CUB-200-2011 DataLoader.

    Args:
        batch_size: Number of samples per batch.
        num_workers: Number of data loading workers.
        root_dir: Root directory of CUB_200_2011.
        is_train: Whether to use the training split.
        transform: Image preprocessing pipeline.
        return_bbox: Whether to return bbox annotations.
        filter_bbox: Keep only single-object images with small bboxes.
        shuffle: Whether to shuffle the dataset.
        mask_dir: Optional SAM2 mask directory.
        return_mask: Whether to return masks (requires mask_dir).

    Returns:
        A PyTorch DataLoader.
    """

    dataset = CUBDataset(
        root_dir=root_dir,
        is_train=is_train,
        transform=transform,
        return_bbox=return_bbox,
        filter_bbox=filter_bbox,
        mask_dir=mask_dir,
        return_mask=return_mask
    )

    collate_fn = collate_fn_with_masks if return_mask else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
