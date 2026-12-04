"""Finding 5: independent A2A interoperability check against the OFFICIAL SDK.

We validate our hand-rolled structures (Agent Card, Message, Task) against the
official `a2a-sdk` (dev-only dependency) type definitions, rather than asserting
compliance by claim.

IMPORTANT, documented limitation: `a2a-sdk` 1.4.x ships the **gRPC/protobuf**
schema (`lf.a2a.v1`), which is a DIFFERENT representation from the A2A
**JSON-RPC / REST JSON** card our implementation targets (per the
`/.well-known/agent-card.json` + `message/send` JSON spec, protocol 0.3.0).
Concretely, the proto `AgentCard` has no `protocolVersion`/`url`/
`preferredTransport` fields (it uses `supportedInterfaces`), so STRICT proto
validation of our JSON card fails on exactly those JSON-surface fields. The
shared CORE fields (name, version, skills, capabilities, input/output modes)
DO validate. We assert that core interoperability and document the surface
divergence instead of claiming full-spec compliance.

If the SDK is not installed, this test is skipped (it is a dev-only aid).
"""

from __future__ import annotations

import pytest

pytest.importorskip("a2a.types", reason="a2a-sdk is a dev-only interop aid")
pytest.importorskip("google.protobuf")

from google.protobuf import json_format  # noqa: E402
import a2a.types as T  # noqa: E402

from common import a2a as A  # noqa: E402


def _card() -> dict:
    return A.build_agent_card(
        name="ShopHub Orders Agent", description="d", url="http://x:8001/",
        version="0.1.0", skills=[A.skill("lookup_order", "Look up", "desc", ["ex"])])


def test_agent_card_core_fields_validate_against_official_proto():
    # Lenient parse ignores the JSON-surface-only fields (documented above);
    # the core fields must populate the official AgentCard proto.
    m = json_format.ParseDict(_card(), T.AgentCard(), ignore_unknown_fields=True)
    assert m.name == "ShopHub Orders Agent"
    assert m.version == "0.1.0"
    assert len(m.skills) == 1 and m.skills[0].id == "lookup_order"
    assert list(m.default_input_modes) == ["application/json", "text/plain"]


def test_strict_proto_validation_diverges_on_json_surface_fields():
    # Pin the EXACT limitation: strict proto validation rejects our JSON card
    # because `protocolVersion` is a JSON-RPC-surface field absent from the
    # SDK's gRPC proto schema. This documents the divergence as a test.
    with pytest.raises(json_format.ParseError) as ei:
        json_format.ParseDict(_card(), T.AgentCard(), ignore_unknown_fields=False)
    assert "protocolVersion" in str(ei.value)


def test_message_and_task_parse_against_official_proto():
    msg = A.make_message(
        [A.data_part({"skill": "lookup_order", "args": {"id": 1}})], context_id="c")
    json_format.ParseDict(msg, T.Message(), ignore_unknown_fields=True)  # no raise

    task = A.make_task_result(context_id="c", artifact_data={"ok": True},
                              artifact_name="lookup_order_result")
    parsed = json_format.ParseDict(task, T.Task(), ignore_unknown_fields=True)
    assert parsed.id
