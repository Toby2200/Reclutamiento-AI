"""
Downloads the local Hugging Face models used by the app into ./models
Run once before starting the app:  python download_models.py
"""
from huggingface_hub import snapshot_download

MODELS = {
    # Embeddings for multilingual feature extraction
    "paraphrase-multilingual-MiniLM-L12-v2": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # Embeddings for CV <-> job semantic similarity
    "paraphrase-MiniLM-L6-v2": "sentence-transformers/paraphrase-MiniLM-L6-v2",
    # Multilingual summarization (used for short texts)
    "xlsum": "csebuetnlp/mT5_multilingual_XLSum",
}

if __name__ == "__main__":
    for local_name, repo_id in MODELS.items():
        target = f"./models/{local_name}"
        print(f"⬇️  Downloading {repo_id} -> {target}")
        snapshot_download(repo_id=repo_id, local_dir=target)
    print("✅ All models downloaded")
