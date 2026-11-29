"""Verify an explicit, hash-pinned pilot-to-benchmark harness transition."""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bridge(harness, qualification, qualified, provenance):
    bridge_path = harness / 'qualification-transition.json'
    bridge = json.loads(bridge_path.read_text())
    assert str(qualification) == bridge['qualification_directory']
    assert qualified['harness_sha256'] == bridge['parent_harness_sha256']
    assert digest(harness / 'harness.sha256') == provenance['harness_sha256']
    for name, expected in bridge['qualification_files'].items():
        assert digest(qualification / name) == expected, name
    validation = json.loads((qualification / 'validation.json').read_text())
    assert validation['passed'] and validation['same_order_outputs_and_logprobs_exact']
    assert validation['nccl_restoration_exact']
    assert set(bridge['changed_parent_files']) == {
        'nixl_projection_model.py', 'nixl_projection_model_inner.sh'
    }
    for name, expected in bridge['parent_files'].items():
        if name in bridge['changed_parent_files']:
            expected = bridge['changed_parent_files'][name]['sha256']
        assert digest(harness / name) == expected, name
    return {
        'transition_sha256': digest(bridge_path),
        'qualification_harness_sha256': bridge['parent_harness_sha256'],
        'benchmark_harness_sha256': provenance['harness_sha256'],
        'qualification_directory': str(qualification),
        'qualification_files': bridge['qualification_files'],
        'scope': 'Same executable model/worker/numerical checks/config/runtime/overlay; explicit orchestration and provenance-only transition.'
    }
