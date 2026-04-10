
python test.py --model_name MODEL_NAME  \
    # --pf_name kl \
    --dataset_name slidevqa \
    --qa_path slideVQA/retrieval_results/qa_pred_RETRIEVAL_METHOD.json \
    --img_root slideVQA/data/doc_imgs  \
    --retrieval_key RETRIEVAL_KEY  \
    --topk 10000000  \
    --res_path slidevqa_res/qa_MODEL_NAME_RETRIEVAL_METHOD.json

