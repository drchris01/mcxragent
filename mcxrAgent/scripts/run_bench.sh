python import_kb.py \
  --input data/chest_bench_kb.csv \
  --index-path data/rag_bench/faiss_index \
  --metadata-path data/rag_bench/metadata.json \
  --images-path data/rag_bench/images \
  --device cuda \
  --skip-missing-images