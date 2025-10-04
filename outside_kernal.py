PROJECT_NAME = "privat_tantrix"


from tlc_ultralytics import YOLO, Settings
import tlc

tlc.register_project_url_alias("TANTRIX_DATA_DIR", "/home/markus/data/privat/tantrix")

SAVE_DIR = "/home/markus/repos/roboxi_3lc/runs/detect/train10"

MODEL_PATH = f"{SAVE_DIR}/weights/best.pt"

TABLE_URL = "/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/datasets/coco_dataset_tantrix/tables/coco_table_tantrix_wo_labels"
coco_table = tlc.Table.from_url(TABLE_URL).latest()

tables = {
    "train": coco_table,
    "test": coco_table,
    "val": coco_table,
}

settings = Settings(
    image_embeddings_dim=2,
    sampling_weights=True,
    exclude_zero_weight_training=True,
    exclude_zero_weight_collection=False,
)

model = YOLO("yolo11n.yaml")
model.load("yolo11n.pt")
results = model.train(tables=tables, settings=settings, epochs=50)

print(results)

# model = YOLO(MODEL_PATH)

model.collect(tables={"val": coco_table}, settings=settings)
