import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional


class Map2D:
    """
    A 2D occupancy grid map for SLAM applications.
    
    The map uses a probabilistic occupancy grid where each cell stores:
    - 0.0: Definitely free space
    - 0.5: Unknown
    - 1.0: Definitely occupied
    
    Uses log-odds representation internally for efficient Bayesian updates.
    """
    
    def __init__(self, width: float, height: float, resolution: float):
        """
        Initialize the 2D map.
        
        Args:
            width: Map width in meters
            height: Map height in meters
            resolution: Grid cell size in meters
        """
        self.width = width
        self.height = height
        self.resolution = resolution
        
        # Calculate grid dimensions
        self.grid_width = int(np.ceil(width / resolution))
        self.grid_height = int(np.ceil(height / resolution))
        
        # Initialize occupancy grid (log-odds representation)
        self.log_odds = np.zeros((self.grid_height, self.grid_width))
        
        # Map origin (center of map in world coordinates)
        self.origin_x = 0
        self.origin_y = 0
        
        # Parameters for occupancy update
        self.log_odds_occ = np.log(0.7 / 0.3)    # Log-odds for occupied
        self.log_odds_free = np.log(0.3 / 0.7)   # Log-odds for free
        self.log_odds_min = -2.0                  # Min log-odds (clamp)
        self.log_odds_max = 2.0                   # Max log-odds (clamp)
        
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert world coordinates to grid indices.
        
        Args:
            x, y: World coordinates in meters
            
        Returns:
            (grid_x, grid_y): Grid cell indices
        """
        grid_x = int((x - self.origin_x) / self.resolution)
        grid_y = int((y - self.origin_y) / self.resolution)
        return grid_x, grid_y
    
    def grid_to_world(self, grid_x: int, grid_y: int) -> Tuple[float, float]:
        """
        Convert grid indices to world coordinates (cell center).
        
        Args:
            grid_x, grid_y: Grid cell indices
            
        Returns:
            (x, y): World coordinates in meters
        """
        x = self.origin_x + (grid_x + 0.5) * self.resolution
        y = self.origin_y + (grid_y + 0.5) * self.resolution
        return x, y
    
    def is_valid(self, grid_x: int, grid_y: int) -> bool:
        """Check if grid coordinates are within map bounds."""
        return 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height
    
    def update_cell(self, grid_x: int, grid_y: int, is_occupied: bool):
        """
        Update a single cell's occupancy using log-odds.
        
        Args:
            grid_x, grid_y: Grid cell indices
            is_occupied: True if cell is occupied, False if free
        """
        if not self.is_valid(grid_x, grid_y):
            return
        
        # Update log-odds
        if is_occupied:
            self.log_odds[grid_y, grid_x] += self.log_odds_occ
        else:
            self.log_odds[grid_y, grid_x] += self.log_odds_free
        
        # Clamp to prevent numerical issues
        self.log_odds[grid_y, grid_x] = np.clip(
            self.log_odds[grid_y, grid_x],
            self.log_odds_min,
            self.log_odds_max
        )
    
    def ray_trace(self, x0: float, y0: float, x1: float, y1: float, 
                  max_range: Optional[float] = None):
        """
        Perform ray tracing from (x0, y0) to (x1, y1).
        Marks cells along ray as free and endpoint as occupied.
        
        Args:
            x0, y0: Ray origin in world coordinates
            x1, y1: Ray endpoint in world coordinates
            max_range: Maximum range to consider (None = no limit)
        """
        # Convert to grid coordinates
        gx0, gy0 = self.world_to_grid(x0, y0)
        gx1, gy1 = self.world_to_grid(x1, y1)
        
        # Check max range
        if max_range is not None:
            dist = np.sqrt((x1 - x0)**2 + (y1 - y0)**2)
            if dist > max_range:
                return
        
        # Bresenham's line algorithm
        cells = self._bresenham_line(gx0, gy0, gx1, gy1)
        
        # Mark all cells along ray as free except last one
        for i, (gx, gy) in enumerate(cells):
            if i < len(cells) - 1:
                self.update_cell(gx, gy, is_occupied=False)
            else:
                # Mark endpoint as occupied
                self.update_cell(gx, gy, is_occupied=True)
    
    def _bresenham_line(self, x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
        """
        Bresenham's line algorithm for ray tracing.
        Returns list of grid cells along the line.
        """
        cells = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        
        x, y = x0, y0
        
        while True:
            if self.is_valid(x, y):
                cells.append((x, y))
            
            if x == x1 and y == y1:
                break
            
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        
        return cells
    
    def update_from_scan(self, robot_x: float, robot_y: float, robot_theta: float,
                        scan_ranges: np.ndarray, scan_angles: np.ndarray):
        """
        Update map from a laser scan.
        
        Args:
            robot_x, robot_y: Robot position in world coordinates
            robot_theta: Robot orientation in radians
            scan_ranges: Array of range measurements
            scan_angles: Array of scan angles relative to robot
        """
        for angle, range_val in zip(scan_angles, scan_ranges):
            # Skip invalid readings
            if range_val <= 0.1 or np.isinf(range_val):
                continue
            
            # Calculate hit point in world frame
            world_angle = robot_theta + angle
            hit_x = robot_x + range_val * np.cos(world_angle)
            hit_y = robot_y + range_val * np.sin(world_angle)
            
            # Update map with ray tracing
            self.ray_trace(robot_x, robot_y, hit_x, hit_y)
    
    def get_occupancy_grid(self) -> np.ndarray:
        """
        Convert log-odds to probability occupancy grid.
        
        Returns:
            Occupancy grid with values [0, 1]
        """
        return 1.0 / (1.0 + np.exp(-self.log_odds))
    
    def get_cell_occupancy(self, grid_x: int, grid_y: int) -> float:
        """Get occupancy probability of a specific cell."""
        if not self.is_valid(grid_x, grid_y):
            return 0.5
        return 1.0 / (1.0 + np.exp(-self.log_odds[grid_y, grid_x]))
    
    def is_occupied(self, x: float, y: float, threshold: float = 0.65) -> bool:
        """
        Check if a world coordinate is occupied.
        
        Args:
            x, y: World coordinates
            threshold: Occupancy threshold (default 0.65)
            
        Returns:
            True if occupied, False otherwise
        """
        gx, gy = self.world_to_grid(x, y)
        if not self.is_valid(gx, gy):
            return False
        return self.get_cell_occupancy(gx, gy) > threshold
    
    def get_free_space_mask(self, threshold: float = 0.35) -> np.ndarray:
        """Get binary mask of free space (occupancy < threshold)."""
        occupancy = self.get_occupancy_grid()
        return occupancy < threshold
    
    def get_occupied_mask(self, threshold: float = 0.65) -> np.ndarray:
        """Get binary mask of occupied space (occupancy > threshold)."""
        occupancy = self.get_occupancy_grid()
        return occupancy > threshold
    
    def get_unknown_mask(self, free_thresh: float = 0.35, 
                        occ_thresh: float = 0.65) -> np.ndarray:
        """Get binary mask of unknown space."""
        occupancy = self.get_occupancy_grid()
        return (occupancy >= free_thresh) & (occupancy <= occ_thresh)
    
    def clear(self):
        """Reset the map to unknown state."""
        self.log_odds = np.zeros((self.grid_height, self.grid_width))
    
    def save(self, filename: str):
        """Save map to file."""
        np.savez(filename,
                 log_odds=self.log_odds,
                 width=self.width,
                 height=self.height,
                 resolution=self.resolution,
                 origin_x=self.origin_x,
                 origin_y=self.origin_y)
        print(f"Map saved to {filename}")
    
    @classmethod
    def load(cls, filename: str):
        """Load map from file."""
        data = np.load(filename)
        map_obj = cls(data['width'], data['height'], data['resolution'])
        map_obj.log_odds = data['log_odds']
        map_obj.origin_x = data['origin_x']
        map_obj.origin_y = data['origin_y']
        print(f"Map loaded from {filename}")
        return map_obj
    
    def visualize(self, robot_pose: Optional[Tuple[float, float, float]] = None,
                 trajectory: Optional[List[Tuple[float, float]]] = None,
                 show: bool = True, save_path: Optional[str] = None):
        """
        Visualize the map.
        
        Args:
            robot_pose: (x, y, theta) robot pose to display
            trajectory: List of (x, y) positions for trajectory
            show: Whether to display the plot
            save_path: Path to save the figure
        """
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Get occupancy grid
        occupancy = self.get_occupancy_grid()
        
        # Display map
        extent = [self.origin_x, self.origin_x + self.width,
                 self.origin_y, self.origin_y + self.height]
        
        ax.imshow(occupancy, cmap='gray_r', origin='lower', 
                 extent=extent, vmin=0, vmax=1)
        
        # Draw trajectory
        if trajectory is not None and len(trajectory) > 0:
            traj = np.array(trajectory)
            ax.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=2, 
                   alpha=0.6, label='Trajectory')
        
        # Draw robot
        if robot_pose is not None:
            x, y, theta = robot_pose
            ax.plot(x, y, 'ro', markersize=10, label='Robot')
            
            # Draw orientation arrow
            arrow_len = 0.5
            dx = arrow_len * np.cos(theta)
            dy = arrow_len * np.sin(theta)
            ax.arrow(x, y, dx, dy, head_width=0.3, head_length=0.3,
                    fc='red', ec='red', linewidth=2)
        
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_title('2D Occupancy Grid Map', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Map visualization saved to {save_path}")
        
        if show:
            plt.show()
        
        return fig, ax
    
    def save_as_png(self, filename: str, robot_pose: Optional[Tuple[float, float, float]] = None,
                    trajectory: Optional[List[Tuple[float, float]]] = None,
                    dpi: int = 150):
        """
        Save the map as a PNG image file.
        
        Args:
            filename: Output filename (should end with .png)
            robot_pose: Optional (x, y, theta) robot pose to display
            trajectory: Optional list of (x, y) positions for trajectory
            dpi: Resolution of the output image (default 150)
        """
        # Ensure filename ends with .png
        if not filename.endswith('.png'):
            filename += '.png'
        
        # Create figure without displaying it
        fig, ax = self.visualize(robot_pose=robot_pose, 
                                trajectory=trajectory, 
                                show=False)
        
        # Save to file
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        plt.close(fig)  # Close to free memory
        
        print(f"Map saved as PNG to {filename}")
        
    def __repr__(self):
        return (f"Map2D(width={self.width}m, height={self.height}m, "
                f"resolution={self.resolution}m, "
                f"grid_size={self.grid_width}x{self.grid_height})")
