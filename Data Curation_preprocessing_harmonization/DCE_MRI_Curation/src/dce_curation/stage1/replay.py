"""Explicit replay of model text bound to the exact serialized request."""
import hashlib
import json

from .qwen import PROMPT_VERSION, SYSTEM_PROMPT, extract_json_object, make_user_prompt, normalize_selection


def request_digest(candidates):
    request = (PROMPT_VERSION, SYSTEM_PROMPT, make_user_prompt(candidates))
    return hashlib.sha256(json.dumps(request, ensure_ascii=False).encode("utf-8")).hexdigest()


class Replay:
    def __init__(self, path):
        self.records = {}
        self.model_id = None
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key, model = row["request_sha256"], row["model_id"]
                if not model or (self.model_id is not None and self.model_id != model):
                    raise ValueError("Replay must declare one consistent model identity")
                self.model_id = model
                if key in self.records and self.records[key] != row["response"]:
                    raise ValueError("Replay contains conflicting responses for an identical request")
                self.records[key] = row["response"]

    def select(self, candidates):
        raw = self.records[request_digest(candidates)]
        return normalize_selection(extract_json_object(raw), [c["candidate_id"] for c in candidates]), raw

    def close(self):
        pass
