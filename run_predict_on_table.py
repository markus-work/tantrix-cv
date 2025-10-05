# %% [markdown]
# # Training

# %%


# %%

VAL_SAVE_DIR = '/home/markus/repos/roboxi_3lc/runs/detect/val29'
LABELS_DIR = f"{VAL_SAVE_DIR}/labels"
SAVE_DIR = "/home/markus/repos/roboxi_3lc/runs/detect/train16"

PROJECT_NAME = "privat_tantrix"

RUN_URL_STR =  '/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/runs/cheesy-element'

MODEL_PATH = f"{SAVE_DIR}/weights/best.pt"

EXISTING_TABLE_URL = f"/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/runs/cheesy-element/reduced_0000"

import tlc

tlc.register_project_url_alias("TANTRIX_DATA_DIR", "/home/markus/data/privat/tantrix")
CLASS_56_TABLE_URL = "/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/datasets/coco_dataset_tantrix/tables/EditedBoundingBoxX9SetWeightIn9RowsTo1"
class_56_table = tlc.Table.from_url(CLASS_56_TABLE_URL).latest()




    


# %%
from tlc_ultralytics import YOLO

model = YOLO(MODEL_PATH)
results_list = []

conf_threshold = 0.0005

for i, image_url in enumerate(class_56_table.get_column("image")):
    image = str(tlc.Url(str(image_url)).expand_aliases())
    print(f"Processing image {i+1}: {image}")
    result_infer = model.predict(str(image), conf=conf_threshold)
    results_list.append(result_infer)

bbs_list_total = []
for results in results_list:
    bbs_list_per_image = []
    r = None
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]


            # Example structure:{
                #     "image_width": 300,
                #     "image_height": 300,
                #     "bb_list": [
                #     {
                #         "x0": 0.6380806565284729,
                #         "x1": 0.26036906242370605,
                #         "y0": 0.786294162273407,
                #         "y1": 0.2718733847141266,
                #         "confidence": 0.13730303943157196,
                #         "iou": 0.9311234951019287,
                #         "label": 34
                #     }
                #     ]
                # }


            bbs_list_per_image.append({
                "x0": xyxy[0],
                "y0": xyxy[1],
                "x1": xyxy[2],
                "y1": xyxy[3],
                "confidence": conf,
                "label": cls_id,
                "iou": 0.0  # Not available from prediction
            })

    bbs_row_for_image = {
        "image_width": r.orig_shape[1] if r else None,
        "image_height": r.orig_shape[0] if r else None,
        "bb_list": bbs_list_per_image
    }
        
    bbs_list_total.append(bbs_row_for_image)


import json
with open("bbs_list_total.json", "w") as f:
    json.dump(bbs_list_total, f)