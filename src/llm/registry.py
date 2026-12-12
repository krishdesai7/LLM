"""Model -> (API key, base URL) resolution.

Everything downstream only ever names a *model*. This module turns that name
into a fully configured OpenAI-compatible client by looking up the provider
that serves it, reading the provider's API key out of the environment, and
pointing the SDK at the provider's base URL.

Resolution order for a model spec:

1. an alias from the user config      (``kimi`` -> ``moonshot/kimi-k2``)
2. an explicit ``provider/model`` pair (``groq/llama-3.3-70b``)
3. a known model-id prefix            (``kimi-k3`` -> moonshot)
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, cast

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping

    from openai import OpenAI

__all__: list[str] = [
    "MissingAPIKeyError",
    "ModelRef",
    "Provider",
    "ReasoningReplay",
    "Registry",
    "UnknownModelError",
    "config_path",
    "make_client",
]


class LLMError(Exception):
    """Base class for errors raised by this package."""


class UnknownModelError(LLMError):
    """The model spec could not be attributed to any known provider."""


class MissingAPIKeyError(LLMError):
    """The provider was resolved but its API key is not in the environment."""


#: How much of a model's earlier reasoning must be sent back to it: none, the
#: current turn's (its tool-call loop), or every assistant message's. Some
#: thinking models lose the thread, or reject the request, without it; it is
#: billed as input, so send no more than the model needs.
ReasoningReplay = Literal["none", "turn", "all"]


@dataclass(frozen=True, slots=True)
class Provider:
    """An OpenAI-compatible API endpoint."""

    name: str
    env_var: str
    base_url: str
    label: str = ""
    #: used when the endpoint needs no real credential (local servers)
    fallback_key: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    #: ``(model-id prefix, replay)`` pairs, first match wins; else ``"none"``
    reasoning_replay: tuple[tuple[str, ReasoningReplay], ...] = ()

    @property
    def title(self) -> str:
        return self.label or self.name

    def replay_for(self, model_id: str) -> ReasoningReplay:
        return next(
            (
                mode
                for prefix, mode in self.reasoning_replay
                if model_id.startswith(prefix)
            ),
            "none",
        )

    def api_key(self) -> str | None:
        """The credential for this provider, or ``None`` if unavailable."""
        key: str = os.environ.get(key=self.env_var, default="").strip()
        return key or self.fallback_key

    def is_ready(self) -> bool:
        return self.api_key() is not None

    def require_api_key(self) -> str:
        key: str | None = self.api_key()
        if key is None:
            msg: str = (
                f"{self.title} needs an API key: set {self.env_var} in your "
                "environment."
            )
            raise MissingAPIKeyError(msg)
        return key


_KIMI_FIXED = ("kimi-k3", "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed")


@dataclass(frozen=True, slots=True)
class ModelRef:
    """A concrete model on a concrete provider."""

    provider: Provider
    model_id: str

    @property
    def spec(self) -> str:
        return f"{self.provider.name}/{self.model_id}"

    @property
    def reasoning_replay(self) -> ReasoningReplay:
        return self.provider.replay_for(self.model_id)

    @property
    def fixed_sampling(self) -> bool:
        """Direct K3 contract. A router or proxy can expose different controls."""
        return (
            self.provider.base_url.rstrip("/") == "https://api.moonshot.ai/v1"
            and self.model_id in _KIMI_FIXED
        )

    def __str__(self) -> str:
        return self.spec


# --------------------------------------------------------------------------
# Built-in providers. Add your own in config.toml under [providers.<name>].
# --------------------------------------------------------------------------

_BUILTIN_PROVIDERS: tuple[Provider, ...] = (
    Provider(
        name="openai",
        env_var="OPENAI_API_KEY",
        base_url="https://api.openai.com/v1",
        label="OpenAI",
    ),
    Provider(
        name="anthropic",
        env_var="ANTHROPIC_API_KEY",
        base_url="https://api.anthropic.com/v1",
        label="Anthropic",
    ),
    Provider(
        name="google",
        env_var="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        label="Google Gemini",
    ),
    Provider(
        name="moonshot",
        env_var="MOONSHOT_API_KEY",
        base_url="https://api.moonshot.ai/v1",
        label="Moonshot (Kimi)",
        # Per Kimi's thinking-model guide: K3, K3.1 Pro and K2.7 Code keep
        # their thinking across turns and need it back on every assistant
        # message; the others need it only within a tool-call loop and ignore
        # older turns' by default.
        reasoning_replay=(
            ("kimi-k3", "all"),
            ("kimi-k2.7-code", "all"),
            ("kimi-", "turn"),
        ),
    ),
    Provider(
        name="deepseek",
        env_var="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com/v1",
        label="DeepSeek",
    ),
    Provider(
        name="xai",
        env_var="XAI_API_KEY",
        base_url="https://api.x.ai/v1",
        label="xAI (Grok)",
    ),
    Provider(
        name="zai",
        env_var="ZAI_API_KEY",
        base_url="https://api.z.ai/api/paas/v4",
        label="Z.ai (GLM)",
    ),
    Provider(
        name="mistral",
        env_var="MISTRAL_API_KEY",
        base_url="https://api.mistral.ai/v1",
        label="Mistral",
    ),
    Provider(
        name="groq",
        env_var="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        label="Groq",
    ),
    Provider(
        name="cerebras",
        env_var="CEREBRAS_API_KEY",
        base_url="https://api.cerebras.ai/v1",
        label="Cerebras",
    ),
    Provider(
        name="together",
        env_var="TOGETHER_API_KEY",
        base_url="https://api.together.xyz/v1",
        label="Together",
    ),
    Provider(
        name="fireworks",
        env_var="FIREWORKS_API_KEY",
        base_url="https://api.fireworks.ai/inference/v1",
        label="Fireworks",
    ),
    Provider(
        name="deepinfra",
        env_var="DEEPINFRA_API_KEY",
        base_url="https://api.deepinfra.com/v1/openai",
        label="DeepInfra",
    ),
    Provider(
        name="perplexity",
        env_var="PERPLEXITY_API_KEY",
        base_url="https://api.perplexity.ai",
        label="Perplexity",
    ),
    Provider(
        name="openrouter",
        env_var="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        label="OpenRouter",
    ),
    Provider(
        name="ollama",
        env_var="OLLAMA_API_KEY",
        base_url="http://localhost:11434/v1",
        label="Ollama (local)",
        fallback_key="ollama",
    ),
    Provider(
        name="lmstudio",
        env_var="LMSTUDIO_API_KEY",
        base_url="http://localhost:1234/v1",
        label="LM Studio (local)",
        fallback_key="lm-studio",
    ),
)

#: Model-id prefixes that identify a provider without an explicit ``provider/``.
#: Longest match wins, so ordering here is irrelevant.
_PREFIX_HINTS: Mapping[str, str] = {
    "gpt-": "openai",
    "chatgpt": "openai",
    "o1": "openai",
    "o3": "openai",
    "o4": "openai",
    "claude-": "anthropic",
    "gemini-": "google",
    "kimi": "moonshot",
    "moonshot": "moonshot",
    "deepseek": "deepseek",
    "grok": "xai",
    "glm-": "zai",
    "mistral": "mistral",
    "ministral": "mistral",
    "magistral": "mistral",
    "codestral": "mistral",
    "devstral": "mistral",
    "pixtral": "mistral",
    "sonar": "perplexity",
}


def config_path() -> Path:
    """Location of the user config file (honours ``$LLM_CONFIG``/XDG)."""
    override: str | None = os.environ.get(key="LLM_CONFIG")
    if override:
        return Path(override).expanduser()
    base: str | None = os.environ.get(key="XDG_CONFIG_HOME")
    root: Path = Path(base).expanduser() if base else Path.home() / ".config"
    return root / "llm" / "config.toml"


@dataclass(frozen=True, slots=True)
class Registry:
    """Providers + aliases, merged from the built-ins and the user config."""

    providers: Mapping[str, Provider]
    aliases: Mapping[str, str]
    default_model: str | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> Self:
        """Build a registry, layering ``config.toml`` over the built-ins."""
        providers: dict[str, Provider] = {p.name: p for p in _BUILTIN_PROVIDERS}
        resolved = path if path is not None else config_path()
        explicit_env = path is None and bool(os.environ.get("LLM_CONFIG"))
        data: Mapping[str, Any] = _read_config(resolved, require=explicit_env)

        for name, raw in _table(data, key="providers").items():
            _validate_provider_name(name)
            providers[name] = _provider_from_config(
                name, raw, existing=providers.get(name)
            )

        aliases: dict[str, str] = {}
        for k, v in _table(data, key="aliases").items():
            if not isinstance(k, str) or not isinstance(v, str):
                msg = "[aliases] entries must map string alias names to string targets"
                raise LLMError(msg)
            cleaned = v.strip()
            if cleaned:
                aliases[k] = cleaned

        default: Any | None = data.get("default_model")
        if default is not None and not isinstance(default, str):
            msg = "default_model must be a string"
            raise LLMError(msg)
        default_model = default.strip() or None if isinstance(default, str) else None
        return cls(
            providers=providers,
            aliases=aliases,
            default_model=default_model,
        )

    # -- lookup ------------------------------------------------------------

    def provider(self, name: str) -> Provider:
        try:
            return self.providers[name]
        except KeyError:
            known: str = ", ".join(sorted(self.providers))
            msg: str = f"unknown provider {name!r}; known providers: {known}"
            raise UnknownModelError(msg) from None

    def ready_providers(self) -> list[Provider]:
        """Providers whose API key is present in the environment."""
        return [p for p in self.sorted_providers() if p.is_ready()]

    def sorted_providers(self) -> list[Provider]:
        return sorted(self.providers.values(), key=lambda p: p.name)

    def resolve(self, spec: str) -> ModelRef:
        """Turn a model spec into a :class:`ModelRef`.

        Accepts an alias, ``provider/model-id``, or a bare model id whose
        prefix identifies the provider.
        """
        name: str = spec.strip()
        if not name:
            msg = "no model given"
            raise UnknownModelError(msg)

        seen: list[str] = [name]
        while (target := self.aliases.get(name)) is not None:
            nxt: str = target.strip()
            if nxt == name:
                break
            if nxt in seen:
                chain = " -> ".join([*seen, nxt])
                msg = f"alias cycle in config: {chain}"
                raise UnknownModelError(msg)
            seen.append(nxt)
            name = nxt

        if "/" in name:
            head, _, tail = name.partition("/")
            if head in self.providers and tail:
                return ModelRef(provider=self.providers[head], model_id=tail)

        hint: str | None = _prefix_hint(model_id=name)
        if hint is not None and hint in self.providers:
            return ModelRef(provider=self.providers[hint], model_id=name)

        msg: str = (
            f"cannot tell which provider serves {spec!r}. "
            f"Use 'provider/model' (e.g. 'moonshot/{name}'), or add an alias "
            f"to {config_path()}."
        )
        raise UnknownModelError(msg)

    def model_profiles(self) -> dict[str, ModelRef]:
        """Resolve aliases and known fixed-sampling specs for the settings UI."""
        specs = {*self.aliases, *_KIMI_FIXED}
        for provider in self.providers.values():
            for model in _KIMI_FIXED:
                ref = ModelRef(provider, model)
                if ref.fixed_sampling:
                    specs.add(ref.spec)
        profiles: dict[str, ModelRef] = {}
        for spec in sorted(specs):
            try:
                profiles[spec] = self.resolve(spec)
            except UnknownModelError:
                continue  # One broken alias must not prevent opening settings.
        return profiles

    # -- clients -----------------------------------------------------------

    def client_for(self, ref: ModelRef, **kwargs: Any) -> OpenAI:
        """An OpenAI SDK client wired to ``ref``'s provider."""
        return make_client(ref.provider, **kwargs)

    def open(self, spec: str, **kwargs: Any) -> tuple[ModelRef, OpenAI]:
        """Resolve ``spec`` and return it alongside a ready client."""
        ref: ModelRef = self.resolve(spec)
        return ref, self.client_for(ref, **kwargs)


def make_client(provider: Provider, **kwargs: Any) -> OpenAI:
    """An OpenAI SDK client pointed at ``provider``."""
    from openai import OpenAI

    if provider.headers:
        kwargs.setdefault("default_headers", dict(provider.headers))
    return OpenAI(
        api_key=provider.require_api_key(),
        base_url=provider.base_url,
        **kwargs,
    )


def _prefix_hint(model_id: str) -> str | None:
    lowered: str = model_id.lower()
    matches: Generator[str] = (p for p in _PREFIX_HINTS if lowered.startswith(p))
    best: str | None = max(matches, key=len, default=None)
    return _PREFIX_HINTS[best] if best is not None else None


def _read_config(path: Path, *, require: bool = False) -> Mapping[str, Any]:
    if not path.is_file():
        if require:
            msg = f"config file not found at {path} ($LLM_CONFIG)"
            raise LLMError(msg)
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg: str = f"could not read config at {path}: {exc}"
        raise LLMError(msg) from exc


def _table(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    if key not in data:
        return {}
    value: Any = data[key]
    if not isinstance(value, dict):
        msg = f"[{key}] must be a table"
        raise LLMError(msg)
    return value


def _validate_provider_name(name: str) -> None:
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or "\0" in name
        or ".." in name
    ):
        msg = f"invalid provider name {name!r}"
        raise LLMError(msg)


def _require_str(value: Any, field_name: str, section: str) -> str:
    if not isinstance(value, str):
        msg = f"[{section}] {field_name} must be a string"
        raise LLMError(msg)
    return value


def _config_headers(
    raw: Mapping[str, Any], name: str, existing: Provider | None
) -> dict[str, str]:
    if "headers" not in raw:
        return dict(existing.headers) if existing else {}
    headers = raw["headers"]
    if not isinstance(headers, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
    ):
        msg = f"[providers.{name}.headers] must be a table of strings"
        raise LLMError(msg)
    return dict(headers)


def _config_replay(
    raw: Mapping[str, Any], name: str, existing: Provider | None
) -> tuple[tuple[str, ReasoningReplay], ...]:
    base = existing.reasoning_replay if existing else ()
    if "reasoning_replay" not in raw:
        return base
    spec = raw["reasoning_replay"]
    items = list(spec.items()) if isinstance(spec, dict) else spec
    if not isinstance(items, list):
        msg = (
            f"[providers.{name}.reasoning_replay] must be a table or "
            "list of [prefix, mode] pairs"
        )
        raise LLMError(msg)
    custom: list[tuple[str, ReasoningReplay]] = []
    for entry in items:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            msg = f"[providers.{name}.reasoning_replay] entries must be [prefix, mode]"
            raise LLMError(msg)
        prefix, mode = entry
        if not isinstance(prefix, str) or mode not in {"none", "turn", "all"}:
            msg = (
                f"[providers.{name}.reasoning_replay] mode must be one of "
                "'none', 'turn', 'all'"
            )
            raise LLMError(msg)
        custom.append((prefix, cast("ReasoningReplay", mode)))
    return (*custom, *base)


def _provider_from_config(
    name: str, raw: Mapping[str, Any], existing: Provider | None
) -> Provider:
    section = f"providers.{name}"
    if not isinstance(raw, dict):
        msg: str = f"[{section}] must be a table"
        raise LLMError(msg)

    env_var: Any = raw.get("env_var", existing.env_var if existing else None)
    base_url: Any = raw.get("base_url", existing.base_url if existing else None)
    if not env_var or not base_url:
        msg = f"[{section}] needs both env_var and base_url"
        raise LLMError(msg)
    env_str = _require_str(env_var, "env_var", section)
    url_str = _require_str(base_url, "base_url", section)
    if not env_str.strip() or not url_str.strip():
        msg = f"[{section}] needs both env_var and base_url"
        raise LLMError(msg)

    label_raw = raw.get("label", existing.label if existing else "")
    label = _require_str(label_raw, "label", section)
    if "fallback_key" in raw:
        fallback_key: str | None = _require_str(
            raw["fallback_key"], "fallback_key", section
        )
    else:
        fallback_key = existing.fallback_key if existing else None

    return Provider(
        name=name,
        env_var=env_str,
        base_url=url_str,
        label=label,
        fallback_key=fallback_key,
        headers=_config_headers(raw, name, existing),
        reasoning_replay=_config_replay(raw, name, existing),
    )


def iter_default_providers() -> Iterator[Provider]:
    """The built-in providers, in declaration order."""
    yield from _BUILTIN_PROVIDERS
