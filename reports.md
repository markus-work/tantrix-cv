# Reports


## Questions

- How to fix similar IOU easily? (just use the mass accept with IOU threshold?)


## Reports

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