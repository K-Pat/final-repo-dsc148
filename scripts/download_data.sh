set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$ROOT/data"
ML_DIR="$DATA_DIR/ml-1m"
ZIP_PATH="$DATA_DIR/ml-1m.zip"

mkdir -p "$DATA_DIR"

if [ -d "$ML_DIR" ] && [ -f "$ML_DIR/ratings.dat" ]; then
  echo "MovieLens 1M already present at $ML_DIR"
  exit 0
fi

curl -L "https://files.grouplens.org/datasets/movielens/ml-1m.zip" -o "$ZIP_PATH"

unzip -o "$ZIP_PATH" -d "$DATA_DIR"

echo "Done: $ML_DIR"
