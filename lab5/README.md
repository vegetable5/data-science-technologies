# Lab Work 5 — Machine Learning & Computer Vision

**Course:** Technologies of Data Science, KPI, group ІМ-31  
**Level:** III (groups 1 + 2 + 3)

## Groups

| Group | Task | Input |
|---|---|---|
| 1 | K-means + hierarchical clustering on tabular data | `npm_react_releases.csv` |
| 2 | Color-based image segmentation via K-means on pixels | `images/group2_image1.png` |
| 3 | Object counting via Canny edge detection + HSV saturation | `images/group3_image1.jpg` |

## Usage

```bash
pip install -r requirements.txt
python lab5.py
```

Results are saved to `results/`.

## Project Structure

```
lab5/
├── lab5.py                  # main script
├── requirements.txt
├── npm_react_releases.csv   # HW1 dataset (Jan 2015 – Dec 2025)
├── images/                  # input images
├── results/                 # output visualizations (11 files)
└── README.md
```
