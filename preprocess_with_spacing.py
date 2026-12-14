import nibabel as nib
import numpy as np
import os
import json
from PIL import Image
import matplotlib.pyplot as plt
import argparse


PALETTE = np.array([
    [0, 0, 0],
    [240, 40, 125],
    [50, 130, 205],
    [0, 210, 210],
    [120, 200, 45],
    [230, 125, 40],
    [150, 45, 200],
    [40, 60, 210],
    [200, 205, 50]
], dtype=np.uint8)


def normalize_image(vol):
    vmin, vmax = np.min(vol), np.max(vol)
    if vmax <= vmin:
        return np.zeros_like(vol, dtype=np.uint8)
    return ((vol - vmin) / (vmax - vmin) * 255).astype(np.uint8)


def downsample_volume_to_scale(vol, scale, order):
    if vol is None:
        return None
    if scale is None:
        return vol
    scale = float(scale)
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if abs(scale - 1.0) < 1e-8:
        return vol
    try:
        from scipy.ndimage import zoom
    except Exception as e:
        raise RuntimeError(f"scipy is required for downsampling, but import failed: {e}")
    zoom_factors = (scale, scale, scale)
    out = zoom(vol, zoom=zoom_factors, order=int(order), mode="nearest")
    if np.issubdtype(vol.dtype, np.integer):
        out = np.rint(out)
    return out.astype(vol.dtype, copy=False)


def combine_segmentation(seg, seg_endpoint, combine_mode="supplement"):
    seg = seg.astype(np.int64)
    seg_endpoint = seg_endpoint.astype(np.int64)
    
    if seg.shape != seg_endpoint.shape:
        raise ValueError(f"seg shape {seg.shape} != seg_endpoint shape {seg_endpoint.shape}")
    
    combined = seg.copy()
    endpoint_mask = seg_endpoint > 0

    print(f"combine_mode = {combine_mode}")
    print(f"seg: shape={seg.shape}, nonzero={np.count_nonzero(seg)}, max={np.max(seg) if seg.size else 0}")
    print(f"seg_endpoint: shape={seg_endpoint.shape}, nonzero={np.count_nonzero(seg_endpoint)}, max={np.max(seg_endpoint) if seg_endpoint.size else 0}")
    
    if not np.any(endpoint_mask):
        return combined.astype(np.uint8)
    
    if combine_mode == "supplement":
        fill_mask = (seg == 0) & endpoint_mask
        fill_count = np.count_nonzero(fill_mask)
        print(f"supplement = {fill_count}")
        combined[fill_mask] = seg_endpoint[fill_mask]
    elif combine_mode == "override":
        override_count = np.count_nonzero(endpoint_mask)
        print(f"override  = {override_count}")
        combined[endpoint_mask] = seg_endpoint[endpoint_mask]
    else:
        raise ValueError(f"Unknown combine_mode: {combine_mode}")
    
    print(f"combined: shape={combined.shape}, nonzero={np.count_nonzero(combined)}, max={np.max(combined) if combined.size else 0}")
    
    return combined.astype(np.uint8)


def extract_direction(image, label, axis, out_dir, binary_label=False):
    os.makedirs(out_dir, exist_ok=True)
    
    img_gray_dir = os.path.join(out_dir, "images")
    os.makedirs(img_gray_dir, exist_ok=True)
    
    has_label = label is not None
    if has_label:
        mask_gray_dir = os.path.join(out_dir, "mask_gray")
        mask_rgb_dir = os.path.join(out_dir, "mask_rgb")
        os.makedirs(mask_gray_dir, exist_ok=True)
        os.makedirs(mask_rgb_dir, exist_ok=True)
    
    total = image.shape[axis]
    print(f"\n axe {axis}: total = {total}")
    
    for i in range(total):
        if axis == 0:
            img_slice = image[i, :, :]
            lab_slice = label[i, :, :] if has_label else None
        elif axis == 1:
            img_slice = image[:, i, :]
            lab_slice = label[:, i, :] if has_label else None
        else:
            img_slice = image[:, :, i]
            lab_slice = label[:, :, i] if has_label else None

        img_slice = np.squeeze(img_slice)
        if img_slice.ndim > 2:
            img_slice = img_slice[..., 0]

        if has_label:
            lab_slice = np.squeeze(lab_slice)
            if lab_slice.ndim > 2:
                lab_slice = lab_slice[..., 0]

        if img_slice.ndim == 2:
            img_slice = img_slice.T
        if has_label and lab_slice.ndim == 2:
            lab_slice = lab_slice.T
        
        img_slice = normalize_image(img_slice)
        Image.fromarray(img_slice).save(os.path.join(img_gray_dir, f"{i:03d}.png"))
        
        if has_label:
            if binary_label:
                lab_slice = (lab_slice > 0).astype(np.uint8) * 255
                Image.fromarray(lab_slice).save(os.path.join(mask_gray_dir, f"{i:03d}.png"))

                rgb = np.zeros((lab_slice.shape[0], lab_slice.shape[1], 3), dtype=np.uint8)
                rgb[lab_slice > 0] = np.array([255, 255, 255], dtype=np.uint8)
                plt.imsave(os.path.join(mask_rgb_dir, f"{i:03d}.png"), rgb)
            else:
                lab_slice = lab_slice.astype(np.uint8)
                Image.fromarray(lab_slice).save(os.path.join(mask_gray_dir, f"{i:03d}.png"))
                
                rgb = PALETTE[lab_slice]
                plt.imsave(os.path.join(mask_rgb_dir, f"{i:03d}.png"), rgb)
        
        if (i+1) % 10 == 0 or i+1 == total:
            print(f"finished {i+1}/{total}")
    
    print(f"axe {axis} done.")


def save_metadata(out_base, volume_shape, spacing, axes_info, 
                 has_endpoint=False, combine_mode=None):

    volume_shape = [int(x) for x in volume_shape]
    spacing = [float(x) for x in spacing]
    physical_size = [float(volume_shape[i] * spacing[i]) for i in range(3)]
    
    metadata = {
        "volume": {
            "shape": volume_shape,
            "spacing": spacing,
            "physical_size": physical_size,
            "description": "Original volume dimensions (no resampling)"
        },
        "axes": axes_info,
        "segmentation": {
            "has_endpoint": has_endpoint,
            "combine_mode": combine_mode if has_endpoint else None
        },
        "notes": {
            "shape_format": "(sagittal, coronal, axial) or (X, Y, Z)",
            "spacing_unit": "mm",
            "axis_mapping": {
                "0": "sagittal (X)",
                "1": "coronal (Y)", 
                "2": "axial (Z)"
            },
            "preprocessing": "No resampling - original spacing preserved"
        }
    }
    
    metadata_path = os.path.join(out_base, "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"    - Volume shape: {volume_shape}")
    print(f"    - Spacing: {spacing} mm")
    print(f"    - Physical size: {[f'{s:.1f}' for s in metadata['volume']['physical_size']]} mm")
    if has_endpoint:
        print(f"    - Endpoint mode: {combine_mode}")


def extract_all(image_nii, label_nii, out_base, 
                seg_endpoint_nii=None, combine_mode="supplement", binary_label=False,
                downsample_scale=0.8):

    img_obj = nib.load(image_nii)
    image = img_obj.get_fdata()

    print("\n[Image info raw]")
    print(f"  ndim: {image.ndim}")
    print(f"  shape: {image.shape}")
    print(f"  dtype: {image.dtype}")
    try:
        print(f"  min/max: {float(np.nanmin(image)):.4f}/{float(np.nanmax(image)):.4f}")
    except Exception:
        pass

    image = np.squeeze(image)
    if image.ndim > 3:
        image = image[..., 0]

    print("\n[Image info after squeeze]")
    print(f"  ndim: {image.ndim}")
    print(f"  shape: {image.shape}")
    print(f"  dtype: {image.dtype}")
    try:
        print(f"  min/max: {float(np.nanmin(image)):.4f}/{float(np.nanmax(image)):.4f}")
    except Exception:
        pass
    
    has_label = bool(label_nii) and os.path.exists(label_nii)
    if has_label:
        label_obj = nib.load(label_nii)
        label = label_obj.get_fdata()

        print("\n[Label info raw]")
        print(f"  ndim: {label.ndim}")
        print(f"  shape: {label.shape}")
        print(f"  dtype: {label.dtype}")
        try:
            unique_vals = np.unique(label)
            unique_vals = unique_vals[:50]
            unique_vals_str = ", ".join([str(int(v)) if float(v).is_integer() else f"{float(v):.4f}" for v in unique_vals])
            print(f"  unique (first {len(unique_vals)}): {unique_vals_str}")
        except Exception:
            pass

        if label.ndim == 4 and label.shape[-1] > 1:
            label_bin = (label > 0).astype(np.uint8)  # [H,W,D,C]
            any_pos = label_bin.any(axis=-1)          # [H,W,D]
            class_idx = label_bin.argmax(axis=-1).astype(np.uint8) + 1  # 1..C
            class_idx[~any_pos] = 0
            label = class_idx
            print(f"  ✓ label converted from multi-channel to indices: num_classes={int(label_bin.shape[-1])}, range=[{int(label.min())},{int(label.max())}]")

        label = np.squeeze(label)
        if label.ndim > 3:
            label = label[..., 0]

        print("\n[Label info after squeeze]")
        print(f"  ndim: {label.ndim}")
        print(f"  shape: {label.shape}")
        print(f"  dtype: {label.dtype}")
        try:
            unique_vals = np.unique(label)
            unique_vals = unique_vals[:50]
            unique_vals_str = ", ".join([str(int(v)) if float(v).is_integer() else f"{float(v):.4f}" for v in unique_vals])
            print(f"  unique (first {len(unique_vals)}): {unique_vals_str}")
        except Exception:
            pass
    else:
        label = None
    
    # load endpoint
    has_endpoint = bool(seg_endpoint_nii) and os.path.exists(seg_endpoint_nii)
    if has_endpoint:
        endpoint_obj = nib.load(seg_endpoint_nii)
        seg_endpoint = endpoint_obj.get_fdata()

        print("\n[Endpoint info raw]")
        print(f"  ndim: {seg_endpoint.ndim}")
        print(f"  shape: {seg_endpoint.shape}")
        print(f"  dtype: {seg_endpoint.dtype}")
        try:
            unique_vals = np.unique(seg_endpoint)
            unique_vals = unique_vals[:50]
            unique_vals_str = ", ".join([str(int(v)) if float(v).is_integer() else f"{float(v):.4f}" for v in unique_vals])

        except Exception:
            pass

        if seg_endpoint.ndim == 4 and seg_endpoint.shape[-1] > 1:
            seg_bin = (seg_endpoint > 0).astype(np.uint8)
            any_pos = seg_bin.any(axis=-1)
            class_idx = seg_bin.argmax(axis=-1).astype(np.uint8) + 1
            class_idx[~any_pos] = 0
            seg_endpoint = class_idx

        seg_endpoint = np.squeeze(seg_endpoint)
        if seg_endpoint.ndim > 3:
            seg_endpoint = seg_endpoint[..., 0]

        print("\n[Endpoint info after squeeze]")
        print(f"  ndim: {seg_endpoint.ndim}")
        print(f"  shape: {seg_endpoint.shape}")
        print(f"  dtype: {seg_endpoint.dtype}")
        try:
            unique_vals = np.unique(seg_endpoint)
            unique_vals = unique_vals[:50]
            unique_vals_str = ", ".join([str(int(v)) if float(v).is_integer() else f"{float(v):.4f}" for v in unique_vals])
            print(f"  unique (first {len(unique_vals)}): {unique_vals_str}")
        except Exception:
            pass
        # combine segmentation
        if label is not None:
            label = combine_segmentation(label, seg_endpoint, combine_mode)
        else:
            label = seg_endpoint.astype(np.uint8)
    
    # acquire spacing and shape
    spacing = img_obj.header.get_zooms()[:3]
    volume_shape = image.shape[:3]

    print(f"  Shape: {volume_shape}")
    print(f"  Spacing: {spacing} mm")
    print(f"  Physical size: ({volume_shape[0]*spacing[0]:.1f}, "
          f"{volume_shape[1]*spacing[1]:.1f}, "
          f"{volume_shape[2]*spacing[2]:.1f}) mm")

    if downsample_scale is not None:
        downsample_scale = float(downsample_scale)
    if downsample_scale is not None and abs(downsample_scale - 1.0) >= 1e-8:
        print(f"down scale = {downsample_scale}")
        try:
            image = downsample_volume_to_scale(image, downsample_scale, order=1)
            if label is not None:
                label = downsample_volume_to_scale(label, downsample_scale, order=0)
        except Exception as e:
            raise RuntimeError(
                "Downsampling failed. Ensure scipy is installed (scipy.ndimage.zoom). "
                f"Original error: {e}"
            )

        volume_shape = image.shape[:3]
        spacing = tuple(float(s) / downsample_scale for s in spacing)

        print(f"  New shape: {volume_shape}")
        print(f"  New spacing: {spacing} mm")
        print(f"  Physical size: ({volume_shape[0]*spacing[0]:.1f}, "
              f"{volume_shape[1]*spacing[1]:.1f}, "
              f"{volume_shape[2]*spacing[2]:.1f}) mm")
    
    # extract all axes
    
    axes_info = {}
    
    # Axial
    axial_dir = os.path.join(out_base, "axial")
    extract_direction(image, label, axis=2, out_dir=axial_dir, binary_label=binary_label)
    axes_info["axial"] = {
        "axis_index": 2,
        "num_slices": volume_shape[2],
        "slice_spacing": float(spacing[2]),
        "description": "Z axis slices"
    }
    
    # Coronal
    coronal_dir = os.path.join(out_base, "coronal")
    extract_direction(image, label, axis=1, out_dir=coronal_dir, binary_label=binary_label)
    axes_info["coronal"] = {
        "axis_index": 1,
        "num_slices": volume_shape[1],
        "slice_spacing": float(spacing[1]),
        "description": "Y axis slices"
    }
    
    # Sagittal
    sagittal_dir = os.path.join(out_base, "sagittal")
    extract_direction(image, label, axis=0, out_dir=sagittal_dir, binary_label=binary_label)
    axes_info["sagittal"] = {
        "axis_index": 0,
        "num_slices": volume_shape[0],
        "slice_spacing": float(spacing[0]),
        "description": "X axis slices"
    }

    save_metadata(
        out_base=out_base,
        volume_shape=volume_shape,
        spacing=spacing,
        axes_info=axes_info,
        has_endpoint=has_endpoint,
        combine_mode=combine_mode if has_endpoint else None
    )

    print(f"output path: {out_base}")
    print(f"  ├── metadata.json ")
    print(f"  ├── axial/")
    print(f"  ├── coronal/")
    print(f"  └── sagittal/")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess medical images: extract slices and save metadata with original spacing preserved"
    )
    parser.add_argument("--image", type=str,
                        default="dataset/prostate/mr_images/case000065.nii.gz",
                        help="File path of input NIfTI image")
    parser.add_argument("--label", type=str,
                        default="dataset/prostate/mr_labels/case000065.nii.gz",
                        help="File path of input NIfTI label (optional)")
    parser.add_argument("--seg_endpoint", type=str, default="",
                        help="File path of endpoint segmentation NIfTI (optional)")
    parser.add_argument("--output", type=str,
                        default="output/prc65/",
                        help="Output directory path")
    parser.add_argument("--combine_mode", type=str,
                        choices=["supplement", "override"],
                        default="supplement",
                        help="Endpoint merge mode: supplement (fill empty area) / override (overwrite)")

    parser.add_argument("--binary_label", default=True,
                        help="Convert label to binary foreground/background: mask gray=0/255, mask rgb=black-white")

    parser.add_argument("--downsample_scale", type=float, default=1.0,
                        help="Downsample 3D volume to target scale (e.g. 0.8). 1.0 = no downsampling")
    
    args = parser.parse_args()
    
    extract_all(
        image_nii=args.image,
        label_nii=args.label,
        out_base=args.output,
        seg_endpoint_nii=args.seg_endpoint,
        combine_mode=args.combine_mode,
        binary_label=args.binary_label,
        downsample_scale=args.downsample_scale
    )


if __name__ == "__main__":
    main()
