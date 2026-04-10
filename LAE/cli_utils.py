import json


def load_json_or_jsonl(path):
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    raise ValueError(f"Unsupported file format: {path}")


def save_json_or_jsonl(data, path):
    if path.endswith(".jsonl"):
        if not isinstance(data, list):
            raise ValueError("JSONL output requires list-like data.")
        with open(path, "w", encoding="utf-8") as file:
            for item in data:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        return
    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
        return
    raise ValueError(f"Unsupported file format: {path}")


def load_name_list(path, key_candidates=None):
    items = load_json_or_jsonl(path)
    if not isinstance(items, list):
        raise ValueError(f"Expected list data in {path}.")

    names = []
    for item in items:
        if isinstance(item, str):
            names.append(item)
            continue
        if isinstance(item, dict):
            if key_candidates is None:
                raise ValueError(f"Dict items in {path} require key_candidates.")
            for key in key_candidates:
                value = item.get(key)
                if value:
                    names.append(value)
                    break
            else:
                raise ValueError(f"Could not extract name from item: {item}")
            continue
        raise ValueError(f"Unsupported item type in {path}: {type(item)!r}")
    return names
