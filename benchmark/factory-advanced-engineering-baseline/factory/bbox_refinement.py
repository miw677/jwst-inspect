from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


# ==================================================
# PARSE RGBA KEY
# ==================================================

def _parse_rgba_key(
    color_str: str
) -> tuple[int, int, int, int]:
    """
    Convert a JSON key such as:

        "(240, 4, 111, 255)"

    into:

        (240, 4, 111, 255)
    """

    values = tuple(
        int(x.strip())
        for x in color_str.strip("()").split(",")
    )

    if len(values) != 4:

        raise ValueError(
            "Expected RGBA tuple with 4 values, "
            f"got: {color_str}"
        )

    return values


# ==================================================
# REFINE SEMANTIC BOUNDING BOXES
# ==================================================

def refine_semantic_bboxes(
    segmentation_image: str | Path,
    segmentation_classes_json: str | Path,
    min_component_pixels: int = 50,
) -> dict[str, Any]:
    """
    Generate subsystem-level 2D bounding boxes from a
    colorized semantic segmentation image.

    Method:

      1. Read semantic color -> class mapping.
      2. Build one binary mask per semantic class.
      3. Find 8-connected components.
      4. Remove components smaller than
         min_component_pixels.
      5. Compute one tight 2D bounding box per
         retained component.

    This operates on semantic regions rather than
    raw USD mesh instances.

    That reduces CAD-level bbox fragmentation while
    preserving engineering-level semantic structure.

    Returns:

        Dictionary containing:

        - image metadata
        - connected-component statistics
        - semantic classes preserved
        - bbox count by class
        - refined bounding-box records
    """

    segmentation_image = Path(
        segmentation_image
    )

    segmentation_classes_json = Path(
        segmentation_classes_json
    )

    # --------------------------------------------------
    # Validate configuration
    # --------------------------------------------------

    if min_component_pixels < 1:

        raise ValueError(
            "min_component_pixels must be >= 1"
        )

    # --------------------------------------------------
    # Validate inputs
    # --------------------------------------------------

    if not segmentation_image.exists():

        raise FileNotFoundError(
            "Segmentation image not found: "
            f"{segmentation_image}"
        )

    if not segmentation_classes_json.exists():

        raise FileNotFoundError(
            "Segmentation class map not found: "
            f"{segmentation_classes_json}"
        )

    # --------------------------------------------------
    # Load semantic class map
    # --------------------------------------------------

    with segmentation_classes_json.open(
        "r"
    ) as file:

        class_json = json.load(
            file
        )

    classes = class_json.get(
        "classes"
    )

    if not isinstance(
        classes,
        dict
    ):

        raise ValueError(
            "segmentation_classes JSON must contain "
            "a 'classes' dictionary"
        )

    color_to_class: dict[
        tuple[int, int, int, int],
        str
    ] = {}

    for (
        color_str,
        metadata
    ) in classes.items():

        rgba = _parse_rgba_key(
            color_str
        )

        if isinstance(
            metadata,
            dict
        ):

            semantic_class = (
                metadata.get(
                    "class"
                )
            )

        else:

            semantic_class = str(
                metadata
            )

        if not semantic_class:

            raise ValueError(
                "Missing semantic class for color "
                f"{color_str}"
            )

        color_to_class[
            rgba
        ] = semantic_class

    # --------------------------------------------------
    # Load segmentation image
    # --------------------------------------------------

    seg = np.array(
        Image.open(
            segmentation_image
        ).convert(
            "RGBA"
        )
    )

    if (
        seg.ndim != 3
        or
        seg.shape[2] != 4
    ):

        raise RuntimeError(
            "Expected RGBA semantic segmentation image."
        )

    height = int(
        seg.shape[0]
    )

    width = int(
        seg.shape[1]
    )

    image_area = (
        width
        *
        height
    )

    # --------------------------------------------------
    # Classes ignored during bbox generation
    # --------------------------------------------------

    ignore_classes = {
        "BACKGROUND",
        "UNLABELLED",
    }

    # --------------------------------------------------
    # 8-connectivity
    #
    # Horizontal, vertical and diagonal touching pixels
    # belong to the same semantic component.
    # --------------------------------------------------

    structure = np.ones(
        (
            3,
            3
        ),
        dtype=np.uint8
    )

    boxes: list[
        dict[str, Any]
    ] = []

    discovered_components = 0
    rejected_components = 0

    # --------------------------------------------------
    # Process each semantic class independently
    # --------------------------------------------------

    for (
        rgba,
        semantic_class
    ) in color_to_class.items():

        if (
            semantic_class
            in
            ignore_classes
        ):

            continue

        rgba_array = np.array(
            rgba,
            dtype=np.uint8
        )

        # --------------------------------------------------
        # Binary class mask
        # --------------------------------------------------

        mask = np.all(
            seg
            ==
            rgba_array,
            axis=2
        )

        # --------------------------------------------------
        # Connected components
        # --------------------------------------------------

        labeled, component_count = (
            ndimage.label(
                mask,
                structure=structure
            )
        )

        discovered_components += int(
            component_count
        )

        # --------------------------------------------------
        # Analyze each connected component
        # --------------------------------------------------

        for component_id in range(
            1,
            component_count + 1
        ):

            ys, xs = np.where(
                labeled
                ==
                component_id
            )

            pixel_count = int(
                len(xs)
            )

            if pixel_count == 0:

                continue

            # --------------------------------------------------
            # Reject tiny semantic fragments
            # --------------------------------------------------

            if (
                pixel_count
                <
                min_component_pixels
            ):

                rejected_components += 1

                continue

            # --------------------------------------------------
            # Tight 2D bbox around visible semantic pixels
            # --------------------------------------------------

            x_min = int(
                xs.min()
            )

            x_max = int(
                xs.max()
            )

            y_min = int(
                ys.min()
            )

            y_max = int(
                ys.max()
            )

            bbox_width = (
                x_max
                -
                x_min
                +
                1
            )

            bbox_height = (
                y_max
                -
                y_min
                +
                1
            )

            bbox_area = (
                bbox_width
                *
                bbox_height
            )

            # --------------------------------------------------
            # Fill ratio
            #
            # Fraction of bbox area actually occupied by
            # semantic-class pixels.
            # --------------------------------------------------

            if bbox_area > 0:

                fill_ratio = (
                    pixel_count
                    /
                    bbox_area
                )

            else:

                fill_ratio = 0.0

            # --------------------------------------------------
            # Store refined bbox
            # --------------------------------------------------

            boxes.append(
                {
                    "semantic_class":
                        semantic_class,

                    "component_id":
                        int(
                            component_id
                        ),

                    "pixel_count":
                        pixel_count,

                    "x_min":
                        x_min,

                    "y_min":
                        y_min,

                    "x_max":
                        x_max,

                    "y_max":
                        y_max,

                    "width":
                        bbox_width,

                    "height":
                        bbox_height,

                    "bbox_area_px":
                        bbox_area,

                    "bbox_area_pct":
                        (
                            100.0
                            *
                            bbox_area
                            /
                            image_area
                        ),

                    "fill_ratio":
                        float(
                            fill_ratio
                        ),
                }
            )

    # --------------------------------------------------
    # Deterministic output order
    #
    # Class alphabetically,
    # then largest visible component first.
    # --------------------------------------------------

    boxes.sort(
        key=lambda item: (
            item[
                "semantic_class"
            ],
            -item[
                "pixel_count"
            ],
            item[
                "component_id"
            ],
        )
    )

    # --------------------------------------------------
    # Assign stable bbox IDs
    # --------------------------------------------------

    for (
        bbox_id,
        box
    ) in enumerate(
        boxes
    ):

        box[
            "bbox_id"
        ] = bbox_id

    # --------------------------------------------------
    # Classes preserved after filtering
    # --------------------------------------------------

    classes_preserved = sorted(
        {
            box[
                "semantic_class"
            ]

            for box in boxes
        }
    )

    # --------------------------------------------------
    # Counts by semantic class
    # --------------------------------------------------

    counts_by_class: dict[
        str,
        int
    ] = {}

    for box in boxes:

        semantic_class = (
            box[
                "semantic_class"
            ]
        )

        counts_by_class[
            semantic_class
        ] = (
            counts_by_class.get(
                semantic_class,
                0
            )
            +
            1
        )

    # --------------------------------------------------
    # Final result
    # --------------------------------------------------

    result = {

        "method":
            "semantic_connected_components",

        "connectivity":
            8,

        "min_component_pixels":
            int(
                min_component_pixels
            ),

        "source_segmentation":
            str(
                segmentation_image
            ),

        "source_classes":
            str(
                segmentation_classes_json
            ),

        "image_width":
            width,

        "image_height":
            height,

        "components_discovered":
            int(
                discovered_components
            ),

        "components_rejected":
            int(
                rejected_components
            ),

        "box_count":
            len(
                boxes
            ),

        "classes_preserved":
            classes_preserved,

        "counts_by_class":
            counts_by_class,

        "boxes":
            boxes,
    }

    return result


# ==================================================
# SAVE REFINED BBOX JSON
# ==================================================

def save_refined_bboxes(
    result: dict[str, Any],
    output_json: str | Path,
) -> None:
    """
    Save refined bbox result to JSON.
    """

    output_json = Path(
        output_json
    )

    output_json.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_json.open(
        "w"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )


# ==================================================
# GENERATE REFINED BBOX PREVIEW
# ==================================================

def generate_refined_bbox_preview(
    rgb_image,
    result: dict[str, Any],
    output_image: str | Path,
) -> None:
    """
    Draw refined semantic bounding boxes on an RGB image.

    rgb_image may be:

      - str / Path
          Path to an RGB or RGBA image.

      - NumPy ndarray
          RGB or RGBA image array.

      - PIL.Image.Image
          Existing PIL image.

    This allows ReplicatorManager to use the in-memory
    RGB annotator result directly rather than waiting
    for counterfactual rgb_rt_XXXX.png to be written.
    """

    from PIL import ImageDraw

    output_image = Path(
        output_image
    )

    # --------------------------------------------------
    # Case 1:
    # File path
    # --------------------------------------------------

    if isinstance(
        rgb_image,
        (
            str,
            Path
        )
    ):

        image = (
            Image.open(
                rgb_image
            )
            .convert(
                "RGB"
            )
        )

    # --------------------------------------------------
    # Case 2:
    # NumPy RGB / RGBA array
    # --------------------------------------------------

    elif isinstance(
        rgb_image,
        np.ndarray
    ):

        rgb_array = np.asarray(
            rgb_image
        )

        if (
            rgb_array.ndim
            !=
            3
        ):

            raise ValueError(
                "RGB preview array must have "
                "3 dimensions."
            )

        channel_count = int(
            rgb_array.shape[
                2
            ]
        )

        if (
            channel_count
            ==
            4
        ):

            rgb_array = (
                rgb_array[
                    :,
                    :,
                    :3
                ]
            )

        elif (
            channel_count
            !=
            3
        ):

            raise ValueError(
                "RGB preview array must have "
                "3 or 4 channels."
            )

        rgb_array = (
            rgb_array
            .astype(
                np.uint8
            )
        )

        image = (
            Image.fromarray(
                rgb_array
            )
            .convert(
                "RGB"
            )
        )

    # --------------------------------------------------
    # Case 3:
    # Existing PIL image
    # --------------------------------------------------

    elif isinstance(
        rgb_image,
        Image.Image
    ):

        image = (
            rgb_image
            .convert(
                "RGB"
            )
        )

    # --------------------------------------------------
    # Unsupported input
    # --------------------------------------------------

    else:

        raise TypeError(
            "rgb_image must be a path, "
            "NumPy array, or PIL Image."
        )

    # --------------------------------------------------
    # Validate preview resolution
    # --------------------------------------------------

    expected_width = int(
        result[
            "image_width"
        ]
    )

    expected_height = int(
        result[
            "image_height"
        ]
    )

    if (
        image.width
        !=
        expected_width
        or
        image.height
        !=
        expected_height
    ):

        raise RuntimeError(
            "RGB/segmentation resolution mismatch. "
            f"RGB={image.width}x{image.height}, "
            f"segmentation="
            f"{expected_width}x{expected_height}"
        )

    draw = ImageDraw.Draw(
        image
    )

    # --------------------------------------------------
    # Draw refined boxes
    # --------------------------------------------------

    for box in result[
        "boxes"
    ]:

        x_min = int(
            box[
                "x_min"
            ]
        )

        y_min = int(
            box[
                "y_min"
            ]
        )

        x_max = int(
            box[
                "x_max"
            ]
        )

        y_max = int(
            box[
                "y_max"
            ]
        )

        semantic_class = str(
            box[
                "semantic_class"
            ]
        )

        # --------------------------------------------------
        # Bounding rectangle
        # --------------------------------------------------

        draw.rectangle(
            [
                x_min,
                y_min,
                x_max,
                y_max
            ],
            outline="white",
            width=2
        )

        # --------------------------------------------------
        # Label
        # --------------------------------------------------

        draw.text(
            (
                x_min + 2,
                y_min + 2
            ),
            semantic_class,
            fill="white"
        )

    # --------------------------------------------------
    # Save preview
    # --------------------------------------------------

    output_image.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image.save(
        output_image
    )
