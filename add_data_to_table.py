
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




run = tlc.init(project_name=PROJECT_NAME, run_name="run_predict_on_table")

label_value_map = {
              "1.0": {
                "internal_name": "YYBRBR"
              },
              "2.0": {
                "internal_name": "YYBRRB"
              },
              "3.0": {
                "internal_name": "RRBBYY"
              },
              "4.0": {
                "internal_name": "YRBRYB"
              },
              "5.0": {
                "internal_name": "YYRBBR"
              },
              "6.0": {
                "internal_name": "RBYBRY"
              },
              "7.0": {
                "internal_name": "BBYRYR"
              },
              "8.0": {
                "internal_name": "BBRYRY"
              },
              "9.0": {
                "internal_name": "YBRBYR"
              },
              "10.0": {
                "internal_name": "YYRBRB"
              },
              "11.0": {
                "internal_name": "RRBYBY"
              },
              "12.0": {
                "internal_name": "RRYBYB"
              },
              "13.0": {
                "internal_name": "BBYRRY"
              },
              "14.0": {
                "internal_name": "YYBBRR"
              },
              "15.0": {
                "internal_name": "GGRYYR"
              },
              "16.0": {
                "internal_name": "GGYRRY"
              },
              "17.0": {
                "internal_name": "YYGRGR"
              },
              "18.0": {
                "internal_name": "YYRGRG"
              },
              "19.0": {
                "internal_name": "RRGYGY"
              },
              "20.0": {
                "internal_name": "RRYGYG"
              },
              "21.0": {
                "internal_name": "GGRRYY"
              },
              "22.0": {
                "internal_name": "YYGRRG"
              },
              "23.0": {
                "internal_name": "GYYRRG"
              },
              "24.0": {
                "internal_name": "GGBRRB"
              },
              "25.0": {
                "internal_name": "GGRRBB"
              },
              "26.0": {
                "internal_name": "BBGRRG"
              },
              "27.0": {
                "internal_name": "RRBGBG"
              },
              "28.0": {
                "internal_name": "GGBBRR"
              },
              "29.0": {
                "internal_name": "RRGBGB"
              },
              "30.0": {
                "internal_name": "GGRBBR"
              },
              "31.0": {
                "internal_name": "GGRYRY"
              },
              "32.0": {
                "internal_name": "RYGYRG"
              },
              "33.0": {
                "internal_name": "GGYRYR"
              },
              "34.0": {
                "internal_name": "GYRYGR"
              },
              "35.0": {
                "internal_name": "GRYRGY"
              },
              "36.0": {
                "internal_name": "GGRBRB"
              },
              "37.0": {
                "internal_name": "BBGRGR"
              },
              "38.0": {
                "internal_name": "BBRGRG"
              },
              "39.0": {
                "internal_name": "RBGBRG"
              },
              "40.0": {
                "internal_name": "RGBGRB"
              },
              "41.0": {
                "internal_name": "GGBRBR"
              },
              "42.0": {
                "internal_name": "BGRGBR"
              },
              "43.0": {
                "internal_name": "GGBBYY"
              },
              "44.0": {
                "internal_name": "BGYGBY"
              },
              "45.0": {
                "internal_name": "GGYYBB"
              },
              "46.0": {
                "internal_name": "GGBYBY"
              },
              "47.0": {
                "internal_name": "GGYBBY"
              },
              "48.0": {
                "internal_name": "GGBYYB"
              },
              "49.0": {
                "internal_name": "YYGBBG"
              },
              "50.0": {
                "internal_name": "YGBGYB"
              },
              "51.0": {
                "internal_name": "BYGYBG"
              },
              "52.0": {
                "internal_name": "GGYBYB"
              },
              "53.0": {
                "internal_name": "YYGBGB"
              },
              "54.0": {
                "internal_name": "YYBGBG"
              },
              "55.0": {
                "internal_name": "BBGYGY"
              },
              "56.0": {
                "internal_name": "BBYGYG"
              }
            }


label_value_map_converted = {float(k): tlc.core.schema.MapElement(internal_name=v["internal_name"]) for k, v in label_value_map.items()}

table_copy = class_56_table.copy(
    table_name="Predictions on Class 56 Table",
    if_exists="rename",
    project_name=PROJECT_NAME,
    dataset_name="coco_dataset_tantrix",
)

with open("bbs_list_total_new.json", "r") as f:
    import json
    bbs_list_total = json.load(f)


bbs_predicted_schema = tlc.BoundingBoxListSchema(
            label_value_map=label_value_map_converted,
            is_prediction=True,
            include_segmentation=False,
        )

table_copy.add_column(
    column_name="bbs_predicted",
    schema=bbs_predicted_schema,
    values=bbs_list_total,
)

table_copy.write_to_url()

# metrics_writer = tlc.MetricsTableWriter(
#     run_url=run.url,
#     foreign_table_url=class_56_table.url,
#     foreign_table_display_name="Input Table",
#     column_schemas={
#         "bbs_predicted": bbs_predicted_schema
#     },
# )



# metrics_writer.add_batch({"bbs_predicted": bbs_list_total},)

# metrics_table = metrics_writer.finalize()

# run.update_metrics(metrics_writer.get_written_metrics_infos())


# run.set_status_completed()
