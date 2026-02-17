PROJECT_NAME = "privat_tantrix"

import tlc

tlc.register_project_url_alias("TANTRIX_DATA_DIR", "/home/markus/data/privat/tantrix")


coco_table = tlc.Table.from_coco(
    annotations_file="<TANTRIX_DATA_DIR>/coco_pose2.json",
    image_folder="<TANTRIX_DATA_DIR>/data1",
    dataset_name="coco_pose_dataset_tantrix",
    table_name="coco_pose_table_tantrix",
    project_name=PROJECT_NAME,
    if_exists="rename",
)

print(coco_table.url)
print(coco_table.columns)


