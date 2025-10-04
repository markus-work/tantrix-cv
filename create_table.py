PROJECT_NAME = "privat_tantrix"

import tlc

tlc.register_project_url_alias("TANTRIX_DATA_DIR", "/home/markus/data/privat/tantrix")


coco_table = tlc.Table.from_coco(
    annotations_file="<TANTRIX_DATA_DIR>/annotations.json",
    image_folder="<TANTRIX_DATA_DIR>/data1",
    dataset_name="coco_dataset_tantrix",
    table_name="coco_table_tantrix_wo_code_labels",
    project_name=PROJECT_NAME,
    if_exists="rename",
)


