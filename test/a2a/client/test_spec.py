"""Tests for framework.a2a.client.spec."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from framework.a2a.client.spec import A2AAgentSpec
from framework.errors import A2AAgentCardMissingInterfaceError


def _make_agent_card(
    name: str = "peer-agent",
    description: str = "Helpful peer",
    urls: list[str] | None = None,
    skills: list[str] | None = None,
) -> SimpleNamespace:
    interfaces = [SimpleNamespace(url=u) for u in (urls if urls is not None else ["http://peer.local/a2a"])]
    skill_objs = [SimpleNamespace(name=s) for s in (skills or [])]
    return SimpleNamespace(
        name=name,
        description=description,
        supported_interfaces=interfaces,
        skills=skill_objs,
    )


class TestA2AAgentSpec:
    def test_from_agent_card_success(self) -> None:
        card = _make_agent_card(name="alpha", urls=["http://alpha/rpc"])
        spec = A2AAgentSpec.from_agent_card(
            agent_card=card,  # type: ignore[arg-type]
            headers={"X-Token": "abc"},
            timeout=15.0,
        )
        assert spec.name == "alpha"
        assert spec.url == "http://alpha/rpc"
        assert spec.headers == {"X-Token": "abc"}
        assert spec.timeout == 15.0

        rep = repr(spec)
        assert "A2AAgentSpec(" in rep
        assert "name='alpha'" in rep
        assert "url='http://alpha/rpc'" in rep

    def test_from_agent_card_missing_interfaces_raises(self) -> None:
        card = _make_agent_card(name="orphan", urls=[])
        with pytest.raises(A2AAgentCardMissingInterfaceError, match="orphan"):
            A2AAgentSpec.from_agent_card(card)  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_from_url_resolves_agent_card(self) -> None:
        card = _make_agent_card(name="remote", urls=["http://remote/rpc"])
        mock_resolver = MagicMock()
        mock_resolver.get_agent_card = AsyncMock(return_value=card)

        with patch(
            "framework.a2a.client.spec.A2ACardResolver",
            return_value=mock_resolver,
        ) as mock_resolver_cls:
            spec = await A2AAgentSpec.from_url(
                url="http://remote",
                headers={"Authorization": "Bearer tok"},
                agent_card_path="/.well-known/custom.json",
                timeout=30.0,
            )

        assert spec.name == "remote"
        assert spec.url == "http://remote/rpc"
        assert spec.headers == {"Authorization": "Bearer tok"}
        assert spec.timeout == 30.0
        _, kwargs = mock_resolver_cls.call_args
        assert kwargs["base_url"] == "http://remote"
        assert kwargs["agent_card_path"] == "/.well-known/custom.json"

    def test_catalog_with_skills_and_xml_escaping(self) -> None:
        card = _make_agent_card(
            name="a&b",
            description="Compare x < y > z",
            skills=["search&find", "run<code"],
        )
        spec = A2AAgentSpec.from_agent_card(card)  # type: ignore[arg-type]
        xml = spec.catalog()
        assert "<name>a&amp;b</name>" in xml
        assert "<description>Compare x &lt; y &gt; z</description>" in xml
        assert "<a2a_skills>" in xml
        assert "<a2a_skill>search&amp;find</a2a_skill>" in xml
        assert "<a2a_skill>run&lt;code</a2a_skill>" in xml

    def test_catalog_without_skills_omits_skills_block(self) -> None:
        card = _make_agent_card(name="simple", description="No skills", skills=[])
        spec = A2AAgentSpec.from_agent_card(card)  # type: ignore[arg-type]
        xml = spec.catalog()
        assert "<name>simple</name>" in xml
        assert "<a2a_skills>" not in xml