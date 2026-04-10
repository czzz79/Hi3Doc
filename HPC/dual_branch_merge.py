import argparse
import json


def load_json_or_jsonl(path):
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError(f"Unsupported file format: {path}")


def save_json_or_jsonl(data, path):
    if path.endswith(".jsonl"):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return
    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        return
    raise ValueError(f"Unsupported file format: {path}")


def merge_results(all_qa, branch1_res, branch2_res, branch1_key, branch2_key, branch1_topk, branch1_offset, output_key):
    branch1_dict = {item["question_id"]: item for item in branch1_res}
    branch2_dict = {item["question_id"]: item for item in branch2_res}

    for qa in all_qa:
        qid = qa["question_id"]
        print(qid)

        branch1_pages = [
            page + branch1_offset
            for page in branch1_dict.get(qid, {}).get(branch1_key, [])[:branch1_topk]
        ]
        branch2_pages = branch2_dict.get(qid, {}).get(branch2_key, [])

        merged_pages = set(branch1_pages).union(set(branch2_pages))
        qa[output_key] = sorted(merged_pages)

    return all_qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="PATH/TO/QA_JSONL_OR_JSON")
    parser.add_argument("--branch1_path", type=str, default="PATH/TO/BRANCH1_JSONL_OR_JSON")
    parser.add_argument("--branch2_path", type=str, default="PATH/TO/BRANCH2_JSONL_OR_JSON")
    parser.add_argument("--output_path", type=str, default="PATH/TO/OUTPUT_JSONL_OR_JSON")
    parser.add_argument("--branch1_key", type=str, default="colpali_pred")
    parser.add_argument("--branch2_key", type=str, default="kept_pages")
    parser.add_argument("--branch1_topk", type=int, default=3)
    parser.add_argument("--branch1_offset", type=int, default=1)
    parser.add_argument("--output_key", type=str, default="combined_pred")
    args = parser.parse_args()

    all_qa = load_json_or_jsonl(args.qa_path)
    branch1_res = load_json_or_jsonl(args.branch1_path)
    branch2_res = load_json_or_jsonl(args.branch2_path)

    merged = merge_results(
        all_qa=all_qa,
        branch1_res=branch1_res,
        branch2_res=branch2_res,
        branch1_key=args.branch1_key,
        branch2_key=args.branch2_key,
        branch1_topk=args.branch1_topk,
        branch1_offset=args.branch1_offset,
        output_key=args.output_key,
    )
    save_json_or_jsonl(merged, args.output_path)


if __name__ == "__main__":
    main()
