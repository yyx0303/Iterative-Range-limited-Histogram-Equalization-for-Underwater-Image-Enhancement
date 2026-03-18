import numpy as np


class CLAHE_Replica:

    def __init__(self, clipLimit=2.0, tileGridSize=(8, 8)):

        self.clipLimit = clipLimit
        self.tileGridSize = tileGridSize  # (tile_rows, tile_cols)
        
    def clip_histogram(self, hist, clipLimit, tile_pixel_count):

        # clipLimit is a multiplier relative to "ideal uniform distribution"
        num_bins = len(hist)
        hist_mean = tile_pixel_count / num_bins  # Mean bin value for ideal uniform distribution
        # Use float for computation, round at the end
        clip_val = clipLimit * hist_mean
        
        # No clipping needed if clipLimit is large
        if clip_val >= tile_pixel_count:
            return hist.astype(np.float64)
        
        # Compute total excess to clip
        excess = np.sum(np.maximum(0, hist.astype(np.float64) - clip_val))
        
        if excess == 0:
            return hist.astype(np.float64)
        
        # Clip excess and redistribute
        hist_clipped = np.clip(hist, 0, clip_val).astype(np.float64)
        
        # Redistribute excess evenly to all bins
        redist = excess / num_bins
        hist_clipped = hist_clipped + redist
        
        return hist_clipped
    
    def compute_cdf(self, hist):

        hist_sum = np.sum(hist)
        if hist_sum == 0:
            # Return linear mapping if histogram is empty
            return np.linspace(0, 255, 256, dtype=np.float32)
        
        # Normalize with higher precision
        hist_norm = hist.astype(np.float64) / hist_sum
        
        # Compute CDF (float64 precision)
        cdf = np.cumsum(hist_norm)
        
        # Map to 0-255 range, convert to float32
        # Use round for consistent precision
        cdf_mapped = (cdf * 255.0).astype(np.float32)
        
        # Ensure last value is 255 (avoid floating point error)
        cdf_mapped[-1] = 255.0
        
        return cdf_mapped
    
    def compute_tile_mapping(self, tile_region):

        # Compute tile histogram
        hist, _ = np.histogram(tile_region.flatten(), bins=256, range=(0, 256))
        tile_pixel_count = tile_region.size
        
        # Apply contrast limiting
        hist_clipped = self.clip_histogram(hist, self.clipLimit, tile_pixel_count)
        
        # Compute CDF
        cdf = self.compute_cdf(hist_clipped)
        
        # Mapping: for input pixel value i, output is cdf[i]
        # CDF is used directly as mapping (256 elements)
        mapping = cdf.copy()
        
        return mapping
    
    def bilinear_interpolate(self, value, x1, x2, y1, y2, v11, v12, v21, v22):

        x, y = value
        
        # Compute weights (float64 precision)
        if abs(x2 - x1) < 1e-10:
            wx = 0.5
        else:
            wx = float((x - x1) / (x2 - x1))
        
        if abs(y2 - y1) < 1e-10:
            wy = 0.5
        else:
            wy = float((y - y1) / (y2 - y1))
        
        # Clamp weights to [0, 1]
        wx = max(0.0, min(1.0, wx))
        wy = max(0.0, min(1.0, wy))
        
        # Bilinear interpolation formula (float64 precision)
        result = (v11 * (1.0 - wx) * (1.0 - wy) +
                  v21 * wx * (1.0 - wy) +
                  v12 * (1.0 - wx) * wy +
                  v22 * wx * wy)
        
        return float(result)
    
    def apply(self, image):

        if len(image.shape) != 2:
            raise ValueError("Input image must be single-channel")
        
        h, w = image.shape
        tile_rows, tile_cols = self.tileGridSize
        
        # Compute actual tile dimensions
        tile_h = h / tile_rows
        tile_w = w / tile_cols
        
        # Store mapping functions for all tiles
        tile_mappings = []
        
        # Step 1: Compute mapping for each tile
        for i in range(tile_rows):
            row_mappings = []
            for j in range(tile_cols):
                # Compute tile boundaries
                y_start = int(i * tile_h)
                y_end = int((i + 1) * tile_h) if i < tile_rows - 1 else h
                x_start = int(j * tile_w)
                x_end = int((j + 1) * tile_w) if j < tile_cols - 1 else w
                
                # Extract tile region
                tile_region = image[y_start:y_end, x_start:x_end]
                
                # Compute mapping for this tile
                mapping = self.compute_tile_mapping(tile_region)
                row_mappings.append(mapping)
            
            tile_mappings.append(row_mappings)
        
        # Step 2: Vectorized bilinear interpolation (key optimization)
        # Create coordinate grid
        y_coords, x_coords = np.mgrid[0:h, 0:w].astype(np.float32)
        
        # Compute tile position for each pixel
        tile_y = y_coords / tile_h
        tile_x = x_coords / tile_w
        
        # Find indices of 4 neighboring tiles
        tile_y0 = np.floor(tile_y).astype(np.int32)
        tile_y1 = np.minimum(tile_y0 + 1, tile_rows - 1)
        tile_x0 = np.floor(tile_x).astype(np.int32)
        tile_x1 = np.minimum(tile_x0 + 1, tile_cols - 1)
        
        # Compute interpolation weights
        # Normalized position relative to tile boundaries
        x1 = tile_x0 * tile_w
        x2 = np.where(tile_x1 < tile_cols, tile_x1 * tile_w, w)
        y1 = tile_y0 * tile_h
        y2 = np.where(tile_y1 < tile_rows, tile_y1 * tile_h, h)
        
        # Compute weights (avoid division by zero)
        wx = (x_coords - x1) / np.maximum(x2 - x1, 1e-10)
        wy = (y_coords - y1) / np.maximum(y2 - y1, 1e-10)
        wx = np.clip(wx, 0.0, 1.0)
        wy = np.clip(wy, 0.0, 1.0)
        
        # Get pixel values as indices
        pixel_values = image.flatten()
        
        # Pre-extract all mapping values (vectorized)
        # Convert tile_mappings to numpy array for indexing
        mappings_array = np.array([[tile_mappings[i][j] for j in range(tile_cols)] 
                                   for i in range(tile_rows)])
        
        # Get mapping values from 4 tiles (advanced indexing)
        # Reshape indices for batch access
        tile_y0_flat = tile_y0.flatten()
        tile_y1_flat = tile_y1.flatten()
        tile_x0_flat = tile_x0.flatten()
        tile_x1_flat = tile_x1.flatten()
        
        # Batch get mapping values
        v11 = mappings_array[tile_y0_flat, tile_x0_flat, pixel_values]  # top-left
        v21 = mappings_array[tile_y0_flat, tile_x1_flat, pixel_values]  # top-right
        v12 = mappings_array[tile_y1_flat, tile_x0_flat, pixel_values]  # bottom-left
        v22 = mappings_array[tile_y1_flat, tile_x1_flat, pixel_values]  # bottom-right
        
        # Reshape back to image shape
        v11 = v11.reshape(h, w).astype(np.float32)
        v21 = v21.reshape(h, w).astype(np.float32)
        v12 = v12.reshape(h, w).astype(np.float32)
        v22 = v22.reshape(h, w).astype(np.float32)
        
        # Vectorized bilinear interpolation
        output = (v11 * (1.0 - wx) * (1.0 - wy) +
                  v21 * wx * (1.0 - wy) +
                  v12 * (1.0 - wx) * wy +
                  v22 * wx * wy)
        
        # Clip to 0-255 and convert to uint8
        output = np.clip(np.round(output), 0, 255).astype(np.uint8)
        
        return output

