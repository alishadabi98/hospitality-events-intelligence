# Kaggle version

This folder has everything needed to publish the project on Kaggle:

- `dataset/` - the synthetic events and e-learning tables, the script that generates them, and `dataset-metadata.json`.
- `DATASET_DESCRIPTION.md` - the dataset description, ready to paste into Kaggle.
- `notebook/` - a self-contained notebook (`hospitality-events-intelligence.ipynb`) and `kernel-metadata.json`. It does not import the `hei` package, so it runs on Kaggle without installing anything.

The notebook uses two Kaggle datasets:
1. [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (public, `hotel_bookings.csv`)
2. the synthetic dataset from `dataset/`

It finds the CSV files by name under `/kaggle/input`, so the folder names Kaggle uses do not matter. A full run takes well under a minute on a CPU session.

## Upload through the website

**1. Dataset**
1. Go to kaggle.com > Create > New Dataset.
2. Drag in the four CSV files and `generate_synthetic_data.py` from `dataset/`.
3. Title: `Yerevan Events and E-Learning (Synthetic)`. Change the URL ending to `yerevan-events-hospitality-elearning-synthetic` if you want it to match the metadata file.
4. Create the dataset, then open its page and click Edit:
   - Subtitle: `Simulated events, exhibitions and e-learning dropout data for hospitality`
   - Description: paste the content of `DATASET_DESCRIPTION.md`
   - License: CC BY 4.0
   - Tags: hotels and accommodations, education, business, tabular
   - Column descriptions are in `dataset-metadata.json` if you want to add them in the Data tab.
5. Set it to Public.

**2. Notebook**
1. Go to Create > New Notebook, then File > Import Notebook and choose `notebook/hospitality-events-intelligence.ipynb`.
2. In the right panel click Add Input and add both datasets (search for "hotel booking demand" by jessemostipak, and your own synthetic dataset).
3. Run All once to check it, then Save Version > Save & Run All.
4. Title: `Hotel cancellations, events and e-learning`, then make it Public.

## Upload with the Kaggle API (optional)

```bash
pip install kaggle             # needs ~/.kaggle/kaggle.json from Kaggle > Settings > API
# if your Kaggle username is not alishadabi98, change "id" in both metadata files first
kaggle datasets create -p kaggle/dataset
kaggle kernels push -p kaggle/notebook
```

The dataset files in `dataset/` are the same as `data/synthetic/`. To rebuild them: `python kaggle/dataset/generate_synthetic_data.py` (seed 42 gives identical files).
