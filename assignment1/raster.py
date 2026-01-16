from typing import Optional, Tuple, List
import numpy as np
from utils import *
from shapes import Shape, SVG, Triangle, Line, Circle


# NOTE feel free to write your own helper functions as long as they're in raster.py
def in_triangle(p: np.ndarray, tri: Triangle) -> bool:
    a, b, c = tri.pts[:3]

    def edge(u, v, w):
        # compute the cross product (v - u) x (w - u)
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])

    e1 = edge(a, b, p)
    e2 = edge(b, c, p)
    e3 = edge(c, a, p)

    return (e1 >= 0 and e2 >= 0 and e3 >= 0) or (e1 <= 0 and e2 <= 0 and e3 <= 0)


def in_circle(p: np.ndarray, circle: Circle) -> bool:
    return np.linalg.norm(p - circle.center) <= circle.radius


def in_line(p: np.ndarray, line: Line) -> bool:
    a, b = line.pts
    ab = b - a
    ab_len_sq = np.dot(ab, ab)
    if ab_len_sq == 0:
        return np.linalg.norm(p - a) <= line.width / 2.0
    t = np.dot(p - a, ab) / ab_len_sq
    if t < 0.0 or t > 1.0:
        return False
    closest = a + t * ab
    return np.linalg.norm(p - closest) <= line.width / 2.0

def viewbox_coordinates_for_pixel(svg: SVG, i: int, j: int, im_w: int, im_h: int, offsets: np.ndarray) -> np.ndarray:
    output = []
    dx = svg.w / im_w
    dy = svg.h / im_h
    for off in offsets:
        x = svg.origin[0] + (j + off[0]) * dx
        y = svg.origin[1] + (i + off[1]) * dy
        output.append(np.array([x, y]))
    return np.array(output)

def get_coverage_for_points(shape: Shape, points: np.ndarray) -> float:
    inside = 0
    for p in points:
        match shape.type:
            case "triangle":
                inside += 1 * in_triangle(p, shape)
            case "circle":
                inside += 1 * in_circle(p, shape)
            case "line":
                inside += 1 * in_line(p, shape)
    return inside / len(points)
        
        
def bounding_box_estimate(shape: Shape, svg: SVG, im_w: int, im_h: int) -> Tuple[int, int, int, int]:
    dx = svg.w / im_w
    dy = svg.h / im_h

    match shape.type:
        case "triangle":
            min_x = np.min(shape.pts[:, 0])
            max_x = np.max(shape.pts[:, 0])
            min_y = np.min(shape.pts[:, 1])
            max_y = np.max(shape.pts[:, 1])
        case "circle":
            min_x = shape.center[0] - shape.radius
            max_x = shape.center[0] + shape.radius
            min_y = shape.center[1] - shape.radius
            max_y = shape.center[1] + shape.radius
        case "line":
            min_x = np.min(shape.pts[:, 0]) - shape.width / 2
            max_x = np.max(shape.pts[:, 0]) + shape.width / 2
            min_y = np.min(shape.pts[:, 1]) - shape.width / 2
            max_y = np.max(shape.pts[:, 1]) + shape.width / 2
        case _:
            return 0, im_h, 0, im_w
    j_min = max(0, int((min_x - svg.origin[0]) / dx)) - 1
    j_max = min(im_w, int((max_x - svg.origin[0]) / dx) + 2)
    i_min = max(0, int((min_y - svg.origin[1]) / dy) - 1)
    i_max = min(im_h, int((max_y - svg.origin[1]) / dy) + 2)

    return i_min, i_max, j_min, j_max

    
def rasterize(
    svg_file: str,
    im_w: int,
    im_h: int,
    output_file: Optional[str] = None,
    background: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    antialias: bool = True,
) -> np.ndarray:
    """
    :param svg_file: filename
    :param im_w: width of image to be rasterized
    :param im_h: height of image to be rasterized
    :param output_file: optional path to save numpy array
    :param background: background color, defaults to white (1, 1 ,1)
    :param antialias: whether to apply antialiasing, defaults to True
    :return: a numpy array of dimension (H,W,3) with RGB values in [0.0,1.0]
    """

    background_arr = np.array(background)
    shapes: List[Shape] = read_svg(svg_file)
    img = np.zeros((im_h, im_w, 3))
    img[:, :, :] = background_arr
    svg = shapes[0]
    assert isinstance(svg, SVG)
    # the first shape in shapes is always the SVG object with the viewbox sizes
    if antialias:
        subs = (0.0, 0.5, 1.0)
        offsets = np.array([(x, y) for y in subs for x in subs])
    else:
        offsets = np.array([(0.5, 0.5)])
    for shape in shapes[1:]:
        i_min, i_max, j_min, j_max = bounding_box_estimate(shape, svg, im_w, im_h)
        for i in range(i_min, i_max):
            for j in range(j_min, j_max):
                points = viewbox_coordinates_for_pixel(svg, i, j, im_w, im_h, offsets)
                a = get_coverage_for_points(shape, points)
                if a > 0:
                    img[i, j] = (1 - a) * img[i, j] + shape.color * a

    if output_file:
        save_image(output_file, img)

    return img


if __name__ == "__main__":
    rasterize("tests/test1.svg", 128, 128, output_file="your_output.png", antialias=False)
