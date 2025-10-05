# Reports


## Questions

- How to fix similar IOU easily? (just use the mass accept with IOU threshold?)


## Reports

### 1.

Got this error when running collect after a training:

```
Results saved to /home/markus/repos/roboxi_3lc/runs/detect/val19
3lc: Reducing image embeddings to 2D with pacmap, this may take a few minutes...
Traceback (most recent call last):
  File "/home/markus/data/privat/tantrix/outside_kernal.py", line 37, in <module>
    model.collect(tables={"val": coco_table}, settings=settings)
  File "/home/markus/data/privat/tantrix/.venv/lib/python3.12/site-packages/tlc_ultralytics/engine/model.py", line 120, in collect
    reduce_embeddings(
  File "/home/markus/data/privat/tantrix/.venv/lib/python3.12/site-packages/tlc_ultralytics/utils/embeddings.py", line 25, in reduce_embeddings
    run.reduce_embeddings_by_foreign_table_url(
  File "<frozen tlc.core.objects.mutable_objects.run>", line 529, in reduce_embeddings_by_foreign_table_url
  File "<frozen tlc.core.objects.mutable_objects.run>", line 572, in _update_metrics_table_urls
  File "<frozen tlc.core.objects.mutable_objects.run>", line 601, in _update_metric_table_infos
  File "<frozen tlc.core.objects.mutable_objects.run>", line 591, in _update_metric_info
  File "<frozen tlc.core.objects.table>", line 2509, in from_url
  File "<frozen tlc.core.object_registry>", line 242, in get_or_create_object_from_url
  File "<frozen tlcurl.url_adapters.file_url_adapter>", line 72, in read_string_content_from_url
FileNotFoundError: [Errno 2] No such file or directory: '/home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/runs/beige-network/metrics_0051/object.3lc.json'
```

## getting metrics

What is the difference between YOLO("yolo11n.yaml") with load and YOLO(MODEL_PATH)?

```python
model = YOLO("yolo11n.yaml")
model.load(MODEL_PATH)

freeze_results = model.train(tables=tables, settings=settings, epochs=10, freeze=10)

print(freeze_results)

results = model.train(tables=tables, settings=settings, epochs=50)
print(results)
```

and

```python

model = YOLO(MODEL_PATH)  # load a pretrained model (recommended for training and val)
model.collect(tables={"val": class_56_table}, settings=settings)
```


I get the error 

```
FileNotFoundError(emojis(f"Dataset '{self.args.data}' for task={self.args.task} not found ❌"))
FileNotFoundError: Dataset 'None' for task=detect not found ❌
``` 

when using the second variant. Why?

## Not getting very low confidence bbs

I do not get very low confidence bbs in the results of collect. Even with conf=0.0005 I only get one prediction with 0.1373

![Only one prediction](image.png)

I tried seeing what data was in a metrics run, and got this:

```
(.venv) markus@markus-ubuntu:~/data/privat/tantrix$ python create_bbs_column.py 
Traceback (most recent call last):
  File "/home/markus/data/privat/tantrix/create_bbs_column.py", line 15, in <module>
    existing_table = tlc.Table.from_url(EXISTING_TABLE_URL).latest()
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<frozen tlc.core.objects.table>", line 1186, in latest
  File "<frozen tlc.core.objects.tables.system_tables.indexing_tables.lineage_helper>", line 69, in latest_revision_descending_from_url
ValueError: Url /home/markus/snap/code/208/.local/share/3LC/projects/privat_tantrix/runs/cheesy-element/reduced_0000 is not present in the indexed Url set.
```

## Foreign table. How to get it into view

run name: `run_predict_on_table`

```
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
```

Foreign key get image?

## Pressing M
Does that accept all predictions for that image, or only the selected one.
I think it only does the selected one

## Restoring edits after a page refresh

It did not respond to me updating the bbs from the bbs by pressing M, so I refreshed the page.
Then my edits were gone.