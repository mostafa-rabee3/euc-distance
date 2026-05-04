# EMNIST Euclidean Distance Recognizer

A simple command-line handwriting recognizer that uses Euclidean distance over normalized EMNIST uppercase letter features.

## Setup

Install the Python dependencies:

```powershell
pip install -r requirements.txt
```

The app expects EMNIST ByClass raw IDX files under:

```text
data/EMNIST/raw/
```

Required files:

```text
emnist-byclass-train-images-idx3-ubyte
emnist-byclass-train-labels-idx1-ubyte
```

## Usage

Run the interactive menu:

```powershell
python app.py
```

Or classify one image directly:

```powershell
python app.py "C:\path\to\letter.png"
```

The first run builds a local reference cache in `data/`. That cache is ignored by git.
