"""Causal 32-event prefix with one observed Kubernetes-resource command retained."""
from collections import deque

ACTOR_POLICIES=('mapped_source_v1','observed_process_v1')


def permission_event_actor(src, dst, relation, policy='mapped_source_v1'):
    if policy not in ACTOR_POLICIES: raise ValueError('unknown A prefix actor policy')
    return dst if policy=='observed_process_v1' and relation=='CLONE' else src


class CausalPermissionPrefix:
    def __init__(self):
        self.tail = deque(maxlen=32)
        self.anchor = None

    def append(self, event):
        terms = event.get("semantic_terms") or ()
        if any(term.startswith("cmd_resource=") for term in terms):
            self.anchor = event
        elif any(term.startswith("cmd_verb=") for term in terms):
            self.anchor = None  # A newer opaque API command supersedes old resource evidence.
        self.tail.append(event)
        recent = list(self.tail)
        anchor = self.anchor
        if (anchor is not None and all(item is not anchor for item in recent)
                and 0 <= int(event["ts_ns"]) - int(anchor["ts_ns"]) <= 1_000_000_000):
            return [anchor, *recent[-31:]]
        return recent


if __name__ == "__main__":
    assert permission_event_actor('parent','child','CLONE')=='parent'
    assert permission_event_actor('parent','child','CLONE','observed_process_v1')=='child'
    assert permission_event_actor('process','file','OPEN','observed_process_v1')=='process'
    prefix = CausalPermissionPrefix()
    first = {"ts_ns": 1, "semantic_terms": ["cmd_verb=create", "cmd_resource=nodes"]}
    prefix.append(first)
    for i in range(40):
        observed = prefix.append({"ts_ns": i + 2, "semantic_terms": []})
    assert len(observed) == 32 and observed[0] is first
    observed = prefix.append({"ts_ns": 43, "semantic_terms": ["cmd_verb=create"]})
    assert first not in observed
