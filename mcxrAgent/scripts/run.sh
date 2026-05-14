python import_kb.py \
  --input data/mia_dx_kb.csv \
  --index-path data/rag_mia/faiss_index \
  --metadata-path data/rag_mia/metadata.json \
  --images-path data/rag_mia/images \
  --device cuda \
  --skip-missing-images


python import_kb.py \
  --input data/mimic_cxr_train_2000_kb.csv \
  --index-path data/mimic_cxr/faiss_index \
  --metadata-path data/mimic_cxr/metadata.json \
  --images-path data/mimic_cxr/images \
  --device cuda \
  --skip-missing-images