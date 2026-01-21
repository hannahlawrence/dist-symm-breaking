#!/usr/bin/env python3
"""
Analysis script for CosmoBench sphere filtering.

This script analyzes the CosmoBench dataset to:
1. Calculate optimal sphere radius based on bounding box analysis
2. Compare point cloud filtering using bounding box vs sphere
3. Generate visualizations showing the difference

Usage:
    python analyze_cosmobench_sphere_filtering.py --data-dir /path/to/cosmobench --max-samples 100
"""

import os
import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
from typing import List, Tuple, Dict
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


def load_cosmobench_sample(dataset_dir: str, max_samples: int = 100) -> List[torch.Tensor]:
    """
    Load a sample of CosmoBench point clouds for analysis.
    
    Args:
        dataset_dir: Directory containing the HDF5 file
        max_samples: Maximum number of samples to load
        
    Returns:
        List of point cloud tensors, each with shape (N, 3)
    """
    h5_path = os.path.join(dataset_dir, "top5000_halos_train.hdf5")
    print(f"Loading CosmoBench data from: {h5_path}")
    
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    
    data_list = []
    
    with h5py.File(h5_path, 'r') as f:
        # Navigate to BSQ group
        bsq_group = f['BSQ']
        
        # Get all subgroup names (BSQ_0, BSQ_1, etc.)
        group_names = [name for name in bsq_group.keys() if name.startswith('BSQ_')]
        group_names = sorted(group_names, key=lambda x: int(x.split('_')[1]))
        
        # Limit to max_samples
        group_names = group_names[:max_samples]
        
        for group_name in group_names:
            group = bsq_group[group_name]
            
            # Read X, Y, Z coordinates
            x = torch.from_numpy(group['X'][:]).float()
            y = torch.from_numpy(group['Y'][:]).float() 
            z = torch.from_numpy(group['Z'][:]).float()
            
            # Stack into (N, 3) tensor
            points = torch.stack([x, y, z], dim=1)
            data_list.append(points)
    
    print(f"Loaded {len(data_list)} point clouds")
    return data_list


def analyze_bounding_boxes(point_clouds: List[torch.Tensor]) -> Dict[str, np.ndarray]:
    """
    Analyze bounding box statistics for the point clouds.
    
    Args:
        point_clouds: List of point cloud tensors
        
    Returns:
        Dictionary with bounding box statistics
    """
    bbox_diagonals = []
    bbox_volumes = []
    bbox_centers = []
    bbox_sizes = []
    
    for points in point_clouds:
        # Calculate bounding box
        min_coords = torch.min(points, dim=0)[0]
        max_coords = torch.max(points, dim=0)[0]
        
        # Bounding box dimensions
        bbox_size = max_coords - min_coords
        bbox_center = (max_coords + min_coords) / 2
        
        # Bounding box diagonal (distance from corner to corner)
        diagonal = torch.norm(bbox_size).item()
        
        # Bounding box volume
        volume = torch.prod(bbox_size).item()
        
        bbox_diagonals.append(diagonal)
        bbox_volumes.append(volume)
        bbox_centers.append(bbox_center.numpy())
        bbox_sizes.append(bbox_size.numpy())
    
    return {
        'diagonals': np.array(bbox_diagonals),
        'volumes': np.array(bbox_volumes),
        'centers': np.array(bbox_centers),
        'sizes': np.array(bbox_sizes)
    }


def calculate_sphere_radius(bbox_stats: Dict[str, np.ndarray], method: str = 'diagonal') -> float:
    """
    Calculate optimal sphere radius based on bounding box analysis.
    
    Args:
        bbox_stats: Bounding box statistics
        method: Method to use ('diagonal', 'volume', 'max_dimension', 'mean_dimension')
        
    Returns:
        Optimal sphere radius
    """
    if method == 'diagonal':
        # Use mean diagonal as radius (sphere will contain most of the bounding box)
        radius = np.mean(bbox_stats['diagonals']) / 2
    elif method == 'volume':
        # Calculate radius from equivalent volume sphere
        mean_volume = np.mean(bbox_stats['volumes'])
        radius = (3 * mean_volume / (4 * np.pi)) ** (1/3)
    elif method == 'max_dimension':
        # Use half of the maximum dimension across all bounding boxes
        max_dims = np.max(bbox_stats['sizes'], axis=1)
        radius = np.mean(max_dims) / 2
    elif method == 'mean_dimension':
        # Use mean of all dimensions
        mean_dims = np.mean(bbox_stats['sizes'], axis=1)
        radius = np.mean(mean_dims) / 2
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return radius


def filter_points_sphere(points: torch.Tensor, center: torch.Tensor, radius: float) -> torch.Tensor:
    """
    Filter points to only include those within a sphere.
    
    Args:
        points: Point cloud tensor (N, 3)
        center: Sphere center (3,)
        radius: Sphere radius
        
    Returns:
        Filtered point cloud tensor
    """
    # Calculate distances from center
    distances = torch.norm(points - center.unsqueeze(0), dim=1)
    
    # Keep points within radius
    mask = distances <= radius
    return points[mask]


def filter_points_bbox(points: torch.Tensor) -> torch.Tensor:
    """
    Filter points to bounding box (no filtering, just return original).
    This is for comparison purposes.
    
    Args:
        points: Point cloud tensor (N, 3)
        
    Returns:
        Original point cloud tensor
    """
    return points


def analyze_filtering_impact(point_clouds: List[torch.Tensor], 
                           sphere_radius: float,
                           sample_indices: List[int] = None) -> Dict[str, np.ndarray]:
    """
    Analyze the impact of sphere filtering vs bounding box filtering.
    
    Args:
        point_clouds: List of point cloud tensors
        sphere_radius: Radius for sphere filtering
        sample_indices: Indices of point clouds to analyze in detail
        
    Returns:
        Dictionary with filtering statistics
    """
    if sample_indices is None:
        sample_indices = list(range(min(10, len(point_clouds))))
    
    bbox_retention_rates = []
    sphere_retention_rates = []
    bbox_point_counts = []
    sphere_point_counts = []
    
    for i, points in enumerate(point_clouds):
        if i not in sample_indices:
            continue
            
        # Calculate bounding box center
        min_coords = torch.min(points, dim=0)[0]
        max_coords = torch.max(points, dim=0)[0]
        bbox_center = (max_coords + min_coords) / 2
        
        # Bounding box filtering (no filtering)
        bbox_filtered = filter_points_bbox(points)
        
        # Sphere filtering
        sphere_filtered = filter_points_sphere(points, bbox_center, sphere_radius)
        
        # Calculate retention rates
        bbox_retention = len(bbox_filtered) / len(points)
        sphere_retention = len(sphere_filtered) / len(points)
        
        bbox_retention_rates.append(bbox_retention)
        sphere_retention_rates.append(sphere_retention)
        bbox_point_counts.append(len(bbox_filtered))
        sphere_point_counts.append(len(sphere_filtered))
    
    return {
        'bbox_retention_rates': np.array(bbox_retention_rates),
        'sphere_retention_rates': np.array(sphere_retention_rates),
        'bbox_point_counts': np.array(bbox_point_counts),
        'sphere_point_counts': np.array(sphere_point_counts)
    }


def create_visualizations(point_clouds: List[torch.Tensor], 
                         sphere_radius: float,
                         output_dir: str = "cosmobench_analysis"):
    """
    Create visualizations comparing bounding box vs sphere filtering.
    
    Args:
        point_clouds: List of point cloud tensors
        sphere_radius: Radius for sphere filtering
        output_dir: Directory to save visualizations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Select a few representative point clouds for visualization
    viz_indices = [0, 1, 2] if len(point_clouds) >= 3 else [0]
    
    for i, idx in enumerate(viz_indices):
        if idx >= len(point_clouds):
            continue
            
        points = point_clouds[idx]
        
        # Calculate bounding box center
        min_coords = torch.min(points, dim=0)[0]
        max_coords = torch.max(points, dim=0)[0]
        bbox_center = (max_coords + min_coords) / 2
        
        # Apply sphere filtering
        sphere_filtered = filter_points_sphere(points, bbox_center, sphere_radius)
        
        # Create 3D visualization
        fig = plt.figure(figsize=(15, 5))
        
        # Original point cloud
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c='blue', alpha=0.6, s=1)
        ax1.set_title(f'Original Point Cloud {idx}\n({len(points)} points)')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # Bounding box visualization
        ax2 = fig.add_subplot(132, projection='3d')
        ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c='blue', alpha=0.6, s=1)
        
        # Draw bounding box
        bbox_size = max_coords - min_coords
        bbox_corners = torch.stack([
            min_coords,
            min_coords + torch.tensor([bbox_size[0], 0, 0]),
            min_coords + torch.tensor([0, bbox_size[1], 0]),
            min_coords + torch.tensor([0, 0, bbox_size[2]]),
            min_coords + torch.tensor([bbox_size[0], bbox_size[1], 0]),
            min_coords + torch.tensor([bbox_size[0], 0, bbox_size[2]]),
            min_coords + torch.tensor([0, bbox_size[1], bbox_size[2]]),
            max_coords
        ])
        
        # Draw bounding box edges
        edges = [
            [0, 1], [0, 2], [0, 3], [1, 4], [1, 5], [2, 4], [2, 6], [3, 5], [3, 6], [4, 7], [5, 7], [6, 7]
        ]
        for edge in edges:
            ax2.plot([bbox_corners[edge[0], 0], bbox_corners[edge[1], 0]],
                    [bbox_corners[edge[0], 1], bbox_corners[edge[1], 1]],
                    [bbox_corners[edge[0], 2], bbox_corners[edge[1], 2]], 'r-', linewidth=2)
        
        ax2.set_title(f'Bounding Box Filtering\n({len(points)} points)')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        # Sphere filtering visualization
        ax3 = fig.add_subplot(133, projection='3d')
        ax3.scatter(sphere_filtered[:, 0], sphere_filtered[:, 1], sphere_filtered[:, 2], 
                   c='green', alpha=0.6, s=1)
        
        # Draw sphere
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x_sphere = sphere_radius * np.outer(np.cos(u), np.sin(v)) + bbox_center[0].item()
        y_sphere = sphere_radius * np.outer(np.sin(u), np.sin(v)) + bbox_center[1].item()
        z_sphere = sphere_radius * np.outer(np.ones(np.size(u)), np.cos(v)) + bbox_center[2].item()
        ax3.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.2, color='red')
        
        ax3.set_title(f'Sphere Filtering (r={sphere_radius:.2f})\n({len(sphere_filtered)} points)')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'point_cloud_comparison_{idx}.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Create summary statistics plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Bounding box diagonal distribution
    bbox_stats = analyze_bounding_boxes(point_clouds)
    axes[0, 0].hist(bbox_stats['diagonals'], bins=20, alpha=0.7, color='blue')
    axes[0, 0].axvline(np.mean(bbox_stats['diagonals']), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(bbox_stats["diagonals"]):.2f}')
    axes[0, 0].set_title('Bounding Box Diagonal Distribution')
    axes[0, 0].set_xlabel('Diagonal Length')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend()
    
    # Bounding box volume distribution
    axes[0, 1].hist(bbox_stats['volumes'], bins=20, alpha=0.7, color='green')
    axes[0, 1].axvline(np.mean(bbox_stats['volumes']), color='red', linestyle='--',
                      label=f'Mean: {np.mean(bbox_stats["volumes"]):.2f}')
    axes[0, 1].set_title('Bounding Box Volume Distribution')
    axes[0, 1].set_xlabel('Volume')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    
    # Point count distribution
    point_counts = [len(pc) for pc in point_clouds]
    axes[1, 0].hist(point_counts, bins=20, alpha=0.7, color='orange')
    axes[1, 0].axvline(np.mean(point_counts), color='red', linestyle='--',
                      label=f'Mean: {np.mean(point_counts):.0f}')
    axes[1, 0].set_title('Point Count Distribution')
    axes[1, 0].set_xlabel('Number of Points')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].legend()
    
    # Sphere radius comparison
    equivalent_sphere_radii = []
    for i, points in enumerate(point_clouds):
        min_coords = torch.min(points, dim=0)[0]
        max_coords = torch.max(points, dim=0)[0]
        bbox_size = max_coords - min_coords
        bbox_volume = torch.prod(bbox_size).item()
        equiv_radius = (3 * bbox_volume / (4 * np.pi)) ** (1/3)
        equivalent_sphere_radii.append(equiv_radius)
    
    axes[1, 1].hist(equivalent_sphere_radii, bins=20, alpha=0.7, color='purple')
    axes[1, 1].axvline(sphere_radius, color='red', linestyle='--', linewidth=2,
                      label=f'Chosen Radius: {sphere_radius:.2f}')
    axes[1, 1].axvline(np.mean(equivalent_sphere_radii), color='blue', linestyle='--',
                      label=f'Mean Equivalent: {np.mean(equivalent_sphere_radii):.2f}')
    axes[1, 1].set_title('Equivalent Sphere Radius Distribution')
    axes[1, 1].set_xlabel('Radius')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'summary_statistics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Analyze CosmoBench sphere filtering')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Directory containing CosmoBench HDF5 file')
    parser.add_argument('--max-samples', type=int, default=100,
                       help='Maximum number of samples to analyze')
    parser.add_argument('--output-dir', type=str, default='cosmobench_analysis',
                       help='Output directory for visualizations')
    parser.add_argument('--radius-method', type=str, default='diagonal',
                       choices=['diagonal', 'volume', 'max_dimension', 'mean_dimension'],
                       help='Method for calculating sphere radius')
    
    args = parser.parse_args()
    
    # Load data
    print("Loading CosmoBench data...")
    point_clouds = load_cosmobench_sample(args.data_dir, args.max_samples)
    
    # Analyze bounding boxes
    print("Analyzing bounding boxes...")
    bbox_stats = analyze_bounding_boxes(point_clouds)
    
    # Calculate optimal sphere radius
    print(f"Calculating sphere radius using method: {args.radius_method}")
    sphere_radius = calculate_sphere_radius(bbox_stats, method=args.radius_method)
    print(f"Optimal sphere radius: {sphere_radius:.4f}")
    
    # Analyze filtering impact
    print("Analyzing filtering impact...")
    filtering_stats = analyze_filtering_impact(point_clouds, sphere_radius)
    
    # Print summary statistics
    print("\n=== SUMMARY STATISTICS ===")
    print(f"Number of point clouds analyzed: {len(point_clouds)}")
    print(f"Mean bounding box diagonal: {np.mean(bbox_stats['diagonals']):.4f}")
    print(f"Mean bounding box volume: {np.mean(bbox_stats['volumes']):.4f}")
    print(f"Mean points per cloud: {np.mean([len(pc) for pc in point_clouds]):.0f}")
    print(f"Sphere radius: {sphere_radius:.4f}")
    print(f"Mean sphere retention rate: {np.mean(filtering_stats['sphere_retention_rates']):.3f}")
    print(f"Mean bbox retention rate: {np.mean(filtering_stats['bbox_retention_rates']):.3f}")
    
    # Create visualizations
    print("Creating visualizations...")
    create_visualizations(point_clouds, sphere_radius, args.output_dir)
    
    print("Analysis complete!")


if __name__ == "__main__":
    main()





