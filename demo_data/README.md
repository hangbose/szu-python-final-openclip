# Retrieval demo data

Five text-to-image and five image-to-text cases share ten local images and their caption+headline text. The cases are curated fine-tuned-model successes, not a full-dataset accuracy estimate. `test.py` calculates its own NumPy embeddings after the exercises are completed; `reference.npz` is an independent teacher FP32 reference.

The project-level `data.csv` contains the original URLs and image hashes. `cases.json` defines the ten reference pairs in their original order. The repository includes both these files and the teacher's `reference.npz`.

From the enclosing student directory:

```powershell
python demo_data/rebuild.py
```

The script checks the ten image hashes and their captions. Missing images are copied from an available local source or downloaded and converted to JPEG. If a tracked reference file or the case list is missing, restore it from Git first. Use `--root` to write a separate demo directory.

For an already-restored dataset:

```powershell
python demo_data/rebuild.py --source-root "C:\path\to\datasets"
```

The optional source folder follows the original `raw/images` paths in the CSV.
