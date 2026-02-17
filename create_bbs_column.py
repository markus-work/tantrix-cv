

VAL_SAVE_DIR = '/home/markus/repos/roboxi_3lc/runs/detect/val29'
LABELS_DIR = f"{VAL_SAVE_DIR}/labels"

PROJECT_NAME = "privat_tantrix"

RUN_URL_STR =  '/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/runs/cheesy-element'


EXISTING_TABLE_URL = f"/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/runs/cheesy-element/reduced_0000"

import tlc

run = tlc.Run.from_url(RUN_URL_STR)



print(run.metrics_tables)