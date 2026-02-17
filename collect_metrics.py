PROJECT_NAME = "privat_tantrix"


from tlc_ultralytics import YOLO, Settings
from ultralytics.utils.metrics import DetMetrics
import tlc

tlc.register_project_url_alias("TANTRIX_DATA_DIR", "/home/markus/data/privat/tantrix")

NUMBER = 24

SAVE_DIR = f"/home/markus/repos/roboxi_3lc/runs/detect/train{NUMBER}"

MODEL_PATH = f"{SAVE_DIR}/weights/best.pt"

CLASS_ONE_TABLE_URL = "/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/datasets/coco_dataset_tantrix/tables/coco_table_tantrix_wo_labels"
class_1_table = tlc.Table.from_url(CLASS_ONE_TABLE_URL).latest()

CLASS_56_TABLE_URL = "/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/datasets/coco_dataset_tantrix/tables/atleast1"
class_56_table = tlc.Table.from_url(CLASS_56_TABLE_URL).latest()

run = tlc.active_run()

if run is None:
    run = tlc.init(project_name=PROJECT_NAME, run_name="run_collect_on_table")

chosen_table = class_56_table

settings = Settings(
    image_embeddings_dim=2,
    sampling_weights=True,
    run_name=run.name,
    exclude_zero_weight_training=True,
    exclude_zero_weight_collection=False,
)



model = YOLO(MODEL_PATH)
collect_results = model.collect(tables={"val": chosen_table}, settings=settings, conf=0.001, save_txt=True, save_conf=True)


val_results = collect_results["val"]


run.set_status_completed()
# import json
# from typing import List, Dict, Any, Optional
# import numpy as np
# from ultralytics import YOLO

# # 56 class names in the order you used
# CLASS_NAMES = [
#     "YYBRBR","YYBRRB","RRBBYY","YRBRYB","YYRBBR","RBYBRY","BBYRYR","BBRYRY","YBRBYR","YYRBRB",
#     "RRBYBY","RRYBYB","BBYRRY","YYBBRR","GGRYYR","GGYRRY","YYGRGR","YYRGRG","RRGYGY","RRYGYG",
#     "GGRRYY","YYGRRG","GYYRRG","GGBRRB","GGRRBB","BBGRRG","RRBGBG","GGBBRR","RRGBGB","GGRBBR",
#     "GGRYRY","RYGYRG","GGYRYR","GYRYGR","GRYRGY","GGRBRB","BBGRGR","BBRGRG","RBGBRG","RGBGRB",
#     "GGBRBR","BGRGBR","GGBBYY","BGYGBY","GGYYBB","GGBYBY","GGYBBY","GGBYYB","YYGBBG","YGBGYB",
#     "BYGYBG","GGYBYB","YYGBGB","YYBGBG","BBGYGY","BBYGYG",
# ]

# # Build the label "map" block: keys must be strings like "1.0", "2.0", ...
# LABEL_MAP = {f"{i+1}.0": {"internal_name": name} for i, name in enumerate(CLASS_NAMES)}

# def to_schema_for_image(
#     image_w: int,
#     image_h: int,
#     preds_xywhn: np.ndarray,   # shape [N,4] normalized xywh
#     preds_cls0: np.ndarray,    # shape [N] 0-based class ids
#     preds_conf: np.ndarray,    # shape [N]
#     gt_xywhn: Optional[np.ndarray] = None  # optional GT to compute IoU
# ) -> List[Dict[str, Any]]:
#     """
#     Return the JSON dict in the requested schema for one image.
#     """
#     bb_items = []
#     for i in range(len(preds_xywhn)):
#         x, y, w, h = map(float, preds_xywhn[i])
#         cls1 = int(preds_cls0[i]) + 1  # convert 0-based -> 1-based
#         conf = float(preds_conf[i])

#         bb_items.append({
#             "x0": x,          # center_x (relative)
#             "x1": w,          # size_x (relative)
#             "y0": y,          # center_y (relative)
#             "y1": h,          # size_y (relative)
#             "confidence": conf,
#             "iou": None,
#             "label": int(cls1)  # 1..56
#         })
#     return bb_items

# for r in val_results:
#     iw, ih = r.orig_shape[1], r.orig_shape[0]
#     xywhn = r.boxes.xywhn.cpu().numpy() if len(r.boxes) else np.zeros((0,4))
#     cls0   = r.boxes.cls.cpu().numpy()   if len(r.boxes) else np.zeros((0,))
#     conf   = r.boxes.conf.cpu().numpy()  if len(r.boxes) else np.zeros((0,))
#     schema = to_schema_for_image(iw, ih, xywhn, cls0, conf)
