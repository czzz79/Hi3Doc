import argparse
import sys
from pathlib import Path

from tqdm import tqdm
from colbert import Searcher
from colbert.infra import Run, RunConfig, ColBERTConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from LAE.cli_utils import load_json_or_jsonl, save_json_or_jsonl


def run_retrieval(all_qa, index_root, nranks, nbits, top_k, output_key):
    with Run().context(RunConfig(nranks=nranks)):
        config = ColBERTConfig(nbits=nbits)
        for qa in tqdm(all_qa, total=len(all_qa)):
            pdf_name = qa["doc_no"]
            question = qa["question"]
            print(question)

            searcher = Searcher(index=pdf_name, index_root=index_root, config=config)
            ranking = searcher.search(question, k=top_k)
            qa[output_key] = ranking[0]

    return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--index_root", type=str, default="PATH/TO/COLBERT_INDEX_ROOT")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--nranks", type=int, default=4)
    parser.add_argument("--nbits", type=int, default=2)
    parser.add_argument("--top_k", type=int, default=1000)
    parser.add_argument("--output_key", type=str, default="colbert_pred")
    args = parser.parse_args()

    all_qa = load_json_or_jsonl(args.qa_path)
    all_qa = run_retrieval(
        all_qa,
        args.index_root,
        args.nranks,
        args.nbits,
        args.top_k,
        args.output_key,
    )
    save_json_or_jsonl(all_qa, args.output_path)


if __name__ == "__main__":
    main()
