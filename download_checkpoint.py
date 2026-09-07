import zipfile
from pathlib import Path

import kagglehub

# ==========================================================================
# Params -- edit these directly, no CLI flags
# ==========================================================================
NOTEBOOK = "reddy42/notebookf54c15e6dc"   # <kaggle-username>/<notebook-slug>
OUTPUT_FILE = "model.zip"                 # filename as listed in the notebook's Output tab
DOWNLOAD_DIR = Path("./geotransolver")    # kagglehub's own cache/download dir
EXTRACT_DIR = Path("checkpoints")         # where to unzip the checkpoint locally


def main():
    zip_path = kagglehub.notebook_output_download(NOTEBOOK, path=OUTPUT_FILE, output_dir=str(DOWNLOAD_DIR))
    print(f"downloaded -> {zip_path}")

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        zf.extractall(EXTRACT_DIR)
    print(f"extracted {len(names)} file(s) -> {EXTRACT_DIR}/")
    for n in names:
        print(f"  {n}")


if __name__ == "__main__":
    main()
