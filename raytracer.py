"""
Octree ray tracer - Python model for SV implementation 
"""

from __future__ import annotations
import numpy as np 
from dataclasses import dataclass
from PIL import Image 
from tqdm import tqdm 
import math

# ---------------------------------------------------------------------------
# World Constants 
# ---------------------------------------------------------------------------
COORD_BITS: int = 10
WORLD_SIZE: int = 1 << COORD_BITS

WORLD_MIN = np.zeros(3, dtype=np.int32)
WORLD_MAX = np.full(3, WORLD_SIZE - 1, dtype=np.int32)

# ---------------------------------------------------------------------------
# Camera 
# ---------------------------------------------------------------------------
IM_HEIGHT: int = 256 
IM_WIDTH: int = 256

CAM_POS = np.array([200, 300, 0], dtype=np.int32)
CAM_DIR = np.array([0, 0, 70], dtype=np.int32)
CAM_UP = np.array([0, 1, 0], dtype=np.int32)
CAM_RIGHT = np.array([1, 0, 0], dtype=np.int32)

# ---------------------------------------------------------------------------
# Materials 
# ---------------------------------------------------------------------------
EMPTY: int = 0

MATERIAL_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0), 
    (255, 255, 255), 
    (0, 255, 0), 
    (0, 0, 255), 
    (255, 0, 0),
)

BACKGROUND_COLOR: tuple[int, int, int] = (155, 150, 105)

# Shading fixed-point scale factor
SHADE_SCALE: int = 8096

# ---------------------------------------------------------------------------
# Node helpers
# ---------------------------------------------------------------------------
_LEAF_FLAG: int = 0x8000

def _make_leaf(material:int) -> int:
    return _LEAF_FLAG | material

def _is_leaf(entry: int) -> bool:
    return bool(entry & _LEAF_FLAG)

def _material(entry: int) -> int:
    return entry & 0x7FFF

def _child_index(entry: int) -> int:
    return entry & 0x7FFF

def build_node_table(nested: list) -> np.ndarray:
    """
    Convert a nested-list scene description to the flat node table 

    Each element of 'nested' is either:
        - an int -> leaf with that material ID
        - a list -> internal node (with 8 children)
    """
    entries: list[int] = []

    def _pack(subtree: list) -> list:
        if len(subtree) != 8:
            raise ValueError("Every octree node must have exactly 8 children. ")
        
        node_idx = len(entries) // 8
        slot_base = len(entries)
        entries.extend([0] * 8)         # Reserve 8 slots for this node

        for octant, child in enumerate(subtree):
            if isinstance(child, list):
                child_idx = _pack(child)
                entries[slot_base + octant] = child_idx 
            else:
                entries[slot_base + octant] = _make_leaf(int(child))
        
        return node_idx

    _pack(nested)
    return np.array(entries, dtype=np.uint16)

# ---------------------------------------------------------------------------
# Scene 
# ---------------------------------------------------------------------------
_SCENE: list = [0, 0, 0, 0, 0, 2, 3, 1]
# Uncomment for a multi-level scene:
_SCENE = [0, 0, 0, 0, [0, 3, 0, 0, 1, [0, 0, 0, 0, 0, 1, 2, 3], 2, 1], 2, 3, 1]

NODE_TABLE: np.ndarray = build_node_table(_SCENE)

# ---------------------------------------------------------------------------
# Traversal logic
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TraversalResult:
    material: int
    node_size: int
    aabb_min: np.ndarray
    aabb_max: np.ndarray

def traverse(pos: np.ndarray) -> TraversalResult:
    """
    Traverse octree given position 

    Each iteration:
        1. Form octant index from current position using depth 
        2. Read from table to check whether this is a leaf 
        3a. If leaf: return material 
        3b. If pointer, update bounding box     
    """
    node_idx: int = 0
    node_size: int = WORLD_SIZE
    aabb_min = WORLD_MIN.copy()

    for depth in range(COORD_BITS):
        coord_bit = COORD_BITS - 1 - depth
        node_size >>= 1

        # Find axis aligned octant index
        x_bit = int((pos[0] >> coord_bit) & 1)
        y_bit  = int((pos[1] >> coord_bit) & 1)
        z_bit  = int((pos[2] >> coord_bit) & 1)
        octant = (z_bit << 2) | (y_bit << 1) | x_bit#

        # Update MIN
        aabb_min = aabb_min + np.array([x_bit, y_bit, z_bit], dtype=np.int32) * node_size

        # Read child 
        entry = int(NODE_TABLE[node_idx * 8 + octant])

        # Material
        if _is_leaf(entry):
            aabb_max = (aabb_min + node_size - 1).astype(np.int32)
            return TraversalResult(_material(entry), node_size, aabb_min.copy(), aabb_max)
        
        # Pointer
        node_idx = _child_index(entry)
    
    # Exhausted precision without leaf - treat as empty
    aabb_max = (aabb_min + node_size - 1).astype(np.int32)
    return TraversalResult(EMPTY, node_size, aabb_min.copy(), aabb_max)


def pixel_ray_dir(px: int, py: int) -> np.ndarray:
    """
    Return integer ray direction for pixel (px, py)
    """
    loop_index = py * IM_WIDTH + px
    temp1 = (loop_index % IM_WIDTH) - IM_WIDTH //2
    temp2 = IM_HEIGHT // 2 - (loop_index >> 8)

    dir_x = CAM_RIGHT[0] * temp1 + CAM_UP[0] * temp2 + CAM_DIR[0]
    dir_y = CAM_RIGHT[1] * temp1 + CAM_UP[1] * temp2 + CAM_DIR[1]
    dir_z = CAM_RIGHT[2] * temp1 + CAM_UP[2] * temp2 + CAM_DIR[2]

    return np.array([dir_x, dir_y, dir_z], dtype=np.int32)


def step_ray(
    ray_pos:  np.ndarray,      # current position (int32)
    ray_dir:  np.ndarray,      # original ray direction (int32)
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    oct_size: int,
) -> tuple[np.ndarray, bool]:
    
    reg_dir = ray_dir.copy().astype(np.int32)
    oct_size_sq = oct_size * oct_size

    # Iteratively try large enough steps until we are 'just outside' the bb
    for _ in range(32):
        mag_sq = int(reg_dir[0]**2 + reg_dir[1]**2 + reg_dir[2]**2)
        if mag_sq >= oct_size_sq:
            break
        reg_dir <<= 1
    
    # Track underflow
    underflow = [False, False, False]

    # Step and havle 
    pos = ray_pos.copy().astype(np.int32)

    for _ in range(32):
        temp_pos = pos + reg_dir

        within = np.array([
            aabb_min[i] <= temp_pos[i] <= aabb_max[i] for i in range(3)
        ])
        just_outside = np.array([
            (temp_pos[i] == aabb_min[i] - 1) or (temp_pos[i] == aabb_max[i] + 1) for i in range(3)
        ])

        in_or_just = within | just_outside
        just_outside_aabb = bool(np.any(just_outside) and np.all(in_or_just))

        in_range = bool(np.all(within) or just_outside_aabb)

        if just_outside_aabb:
            # Take step, check world bounds, exit 
            new_pos = temp_pos.astype(np.int32)

            within_world = bool(
                np.all(new_pos >= 0) and np.all(new_pos <= WORLD_MAX)
            )
            return new_pos, within_world

        else:
            # Biggest possible step without overstepping (still in bb)
            if in_range:
                pos = temp_pos.copy()
            
            # Have direction with underflow protection 
            for axis in range(3):
                val = int(reg_dir[axis])
                if val == 1 or val == -1:
                    underflow[axis] = True
                elif val != 0:
                    reg_dir[axis] = val >> 1 if val > 0 else -((-val) >> 1)
    # Shouldn't reach here 
    return pos.astype(np.int32), False 


# ---------------------------------------------------------------------------
# Shading logic
# ---------------------------------------------------------------------------
def compute_normal(
    ray_dir:  np.ndarray,
    ray_pos:  np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
) -> np.ndarray:
    """ Return face normal as int array"""
    abs_d = np.abs(ray_dir)
    normal = np.zeros(3, dtype=np.int32)

    # Build axis priority from dominant direction 
    if abs_d[0] >= abs_d[1] and abs_d[0] >= abs_d[2]:
        priority = [0, 1, 2] if abs_d[1] >= abs_d[2] else [0, 2, 1]
    elif abs_d[1] >= abs_d[0] and abs_d[1] >= abs_d[2]:
        priority = [1, 0, 2] if abs_d[0] >= abs_d[2] else [1, 2, 0]
    else:
        priority = [2, 0, 1] if abs_d[0] >= abs_d[1] else [2, 1, 0]

    # Check faces in prioroty order 
    for axis in priority:
        if ray_pos[axis] == aabb_min[axis]:
            normal[axis] = -1
            return normal
        if ray_pos[axis] == aabb_max[axis]:
            normal[axis] = 1
            return normal
    
    return normal 
            
def shade(
        normal: np.ndarray,
        ray_pos: np.ndarray,
        material_id: int,
) -> tuple[int, int, int]:
    
    base_r, base_g, base_b = MATERIAL_COLORS[material_id]

    # Light direction (cam is light source)
    light_dir = CAM_POS.astype(np.int32) - ray_pos.astype(np.int32)

    # Magnitude  
    mag_sq = int(light_dir[0]**2 + light_dir[1]**2 + light_dir[2]**2)
    mag = math.isqrt(mag_sq)
    if mag == 0:
        mag = 1
    
    # Normalisation 
    norm_light = (light_dir * SHADE_SCALE) // mag

    # Brightness (dot product of normalised light and surface normal)
    brightness = int(
        norm_light[0] * normal[0] +
        norm_light[1] * normal[1] +
        norm_light[2] * normal[2]
    )

    # Output colour 
    r = min(max(base_r * brightness // SHADE_SCALE, 0), 255)
    g = min(max(base_g * brightness // SHADE_SCALE, 0), 255)
    b = min(max(base_b * brightness // SHADE_SCALE, 0), 255)

    return int(r), int(g), int(b)

# ---------------------------------------------------------------------------
# Render loop
# ---------------------------------------------------------------------------
def render() -> np.ndarray:
    image = np.zeros((IM_HEIGHT, IM_WIDTH, 3), dtype=np.uint8)

    with tqdm(total=IM_HEIGHT * IM_WIDTH, desc="Rendering", unit="px") as pbar:
        for py in range(IM_HEIGHT):
            for px in range(IM_WIDTH):
                ray_dir = pixel_ray_dir(px, py)

                # Skip zero directions
                if ray_dir[0] == 0 and ray_dir[1] == 0 and ray_dir[2] == 0:
                    image[py, px] = BACKGROUND_COLOR
                    pbar.update(1)
                    continue

                pos = CAM_POS.copy()
                color = BACKGROUND_COLOR
                within_world = bool(
                    np.all(pos >= 0) and np.all(pos <= WORLD_MAX)
                )

                while within_world:
                    result = traverse(pos)

                    if result.material != EMPTY:
                        normal = compute_normal(
                            ray_dir, pos, result.aabb_min, result.aabb_max
                        )
                        color = shade(normal, pos, result.material)
                        break

                    pos, within_world = step_ray(
                        pos, ray_dir,
                        result.aabb_min, result.aabb_max,
                        result.node_size,
                    )

                image[py, px] = color
                pbar.update(1)

    return image

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    img = Image.fromarray(render(), "RGB")
    img.save("ray_traced_image.png")
    img.show()
    print("Done.")



