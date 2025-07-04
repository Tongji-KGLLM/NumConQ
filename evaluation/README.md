# Evaluation Script Usage

This document describes how to use the `eval.sh` script for evaluating embedding models in this project.

## Overview

The `eval.sh` script automates the process of generating document and query embeddings, and then runs experiments on specified datasets. You can easily modify the embedding models, output directories, and datasets by editing the variables at the top of the script.

## Key Variables

- `embed_model_query`: The embedding model used for queries.  
  Example: `HybridDigitContrieverV2`
- `embed_model_doc`: The embedding model used for documents.  
  Example: `HybridDigitContrieverV2`
- `query_embed_save_dir`: Directory to save query embeddings.  
  Example: `./temp_embed_files/numcial_constraint_v9/query`
- `doc_embed_save_dir`: Directory to save document embeddings.  
  Example: `./temp_embed_files/numcial_constraint_v9/docs`
- `datasets`: List of datasets to process.  
  Example: `("all_data")`

## Main Steps

1. **Generate Document Embeddings**  
   The script first generates document embeddings using `embed_doc.py`.

2. **Process Each Dataset**  
   For each dataset in the `datasets` list:
   - Generates query embeddings using `embed_query.py`
   - Runs the experiment using `experiment.py`

## How to Run

1. Open a terminal and navigate to the `evaluation` directory.
2. Run the script:

    ```bash
    bash eval.sh
    ```

3. You can modify the variables at the top of the script to change the embedding models, output directories, or datasets.

## Customization

- To use different embedding models, change the values of `embed_model_query` and `embed_model_doc`.
- To evaluate on different datasets, modify the `datasets` array.
- To change where embeddings are saved, update `query_embed_save_dir` and `doc_embed_save_dir`.

## Example

```bash
# Change the embedding model and dataset in eval.sh:
embed_model_query="YourModelName"
embed_model_doc="YourModelName"
datasets=("your_dataset")

# Then run:
bash eval.sh