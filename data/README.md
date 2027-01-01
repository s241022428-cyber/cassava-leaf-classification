# Dataset

- **Name:** Cassava Leaf Disease Classification
- **Original source:** https://www.kaggle.com/c/cassava-leaf-disease-classification
- **Downloaded from (mirror):** https://huggingface.co/datasets/yt0609/cassava-leaf-disease-classification
- **Images:** 21,397 labelled images, 5 classes

| Label | Class | Images |
|---|---|---|
| 0 | Cassava Bacterial Blight (CBB) | 1,087 |
| 1 | Cassava Brown Streak Disease (CBSD) | 2,189 |
| 2 | Cassava Green Mottle (CGM) | 2,386 |
| 3 | Cassava Mosaic Disease (CMD) | 13,158 |
| 4 | Healthy | 2,577 |

The dataset is not included in this repository. Check the competition rules on Kaggle for the terms of use.

## Download

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="yt0609/cassava-leaf-disease-classification",
                  repo_type="dataset", local_dir="cassava")
```
