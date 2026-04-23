import os
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np

def process_tsv_embeddings(model_name='all-MiniLM-L6-v2'):
    # 1. Configuration
    input_dir = Path("LLMDrivenOntologyDev/WikipediaData/MakingTSVs/Enslaved/EnslavedTSV")
    output_dir = Path("Embeddings_Output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the model (this will download it on the first run)
    print("Loading Sentence Transformer model...")
    model = SentenceTransformer(model_name, device='mps')

    # 2. Iterate through TSV files
    tsv_files = list(input_dir.glob("*.tsv"))

    if not tsv_files:
        print(f"No TSV files found in {input_dir}")
        return

    for tsv_path in tsv_files:
        print(f"Processing: {tsv_path.name}")

        try:
            # Read TSV (assuming no header based on your column description)
            # If there is a header, remove header=None
            df = pd.read_csv(tsv_path, sep='\t', header=None)

            # 3. Create sentences from the first three columns
            # We use .astype(str) to ensure no errors with numerical data
            sentences = df.iloc[:, 0].astype(str) + " " + \
                        df.iloc[:, 1].astype(str) + " " + \
                        df.iloc[:, 2].astype(str)
            sentences = sentences.tolist()

            # 4. Generate Embeddings
            embeddings = model.encode(sentences, show_progress_bar=True)

            model_name_save = model_name.replace('/', '_')

            # 5. Save to Disk
            # Naming convention: OriginalName_embeddings.npy
            output_filename = f"{tsv_path.stem}_{model_name_save}_embeddings.npy"
            output_path = output_dir / output_filename

            np.save(output_path, embeddings)
            print(f"Saved {len(embeddings)} embeddings to {output_path}")

        except Exception as e:
            print(f"Error processing {tsv_path.name}: {e}")

if __name__ == "__main__":
    #process_tsv_embeddings(model_name = 'Qwen/Qwen3-Embedding-8B')
    process_tsv_embeddings()

