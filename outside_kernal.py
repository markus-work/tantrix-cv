PROJECT_NAME = "privat_tantrix"


from tlc_ultralytics import YOLO, Settings
import tlc

tlc.register_project_url_alias("TANTRIX_DATA_DIR", "/home/markus/data/privat/tantrix")

NUMBER = 23

SAVE_DIR = f"/home/markus/repos/roboxi_3lc/runs/detect/train{NUMBER}"

MODEL_PATH = f"{SAVE_DIR}/weights/best.pt"

CLASS_ONE_TABLE_URL = "/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/datasets/coco_dataset_tantrix/tables/coco_table_tantrix_wo_labels"
class_1_table = tlc.Table.from_url(CLASS_ONE_TABLE_URL).latest()

CLASS_56_TABLE_URL = "/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/datasets/coco_dataset_tantrix/tables/confirming_where_multi_boundingbox"
class_56_table = tlc.Table.from_url("CLASS_56_TABLE_URL").latest()

chosen_table = class_56_table

tables = {
    "train": chosen_table,
    "test": chosen_table,
    "val": chosen_table,
}

settings = Settings(
    image_embeddings_dim=2,
    sampling_weights=True,
    exclude_zero_weight_training=True,
    exclude_zero_weight_collection=False,
)

model = YOLO("yolo11n.yaml")
model.load(MODEL_PATH)

# freeze_results = model.train(tables=tables, settings=settings, epochs=50, freeze=10)

# print(freeze_results)

results = model.train(tables=tables, settings=settings, epochs=1000, patience=0)

print(results)

# model = YOLO(MODEL_PATH)  # load a pretrained model (recommended for training and val)
# model.collect(tables={"val": chosen_table}, settings=settings)
