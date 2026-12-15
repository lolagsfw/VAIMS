import fiftyone as fo
import fiftyone.zoo as foz

# 1. Classes available in COCO: person, bottle, handbag, backpack, laptop, cell phone, book
coco_dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections"],
    classes=["person", "bottle", "handbag", "backpack", "laptop", "cell phone"],
    max_samples=500,  # Adjust based on how many images you want
)

# Export directly to YOLO format
coco_dataset.export(
    export_dir="./yolo_dataset_coco",
    dataset_type=fo.types.YOLOv5Dataset,  # Works for YOLOv5/v8/v11
    classes=["person", "bottle", "handbag", "backpack", "laptop", "cell phone"],
)