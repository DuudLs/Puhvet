"""Deterministic entity alias resolution and unresolved queue for V2 resolver."""

import re
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.schema import EntityAliasRow
from src.ingestion.base import ensure_utc

AliasLookupFn = Callable[[str, str, str, str], Awaitable[str | None]]

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _normalize_lookup_key(value: str) -> str:
    """Normalize entity names for case- and whitespace-insensitive alias lookup."""
    return " ".join(value.split()).casefold()


def slugify_identifier(value: str) -> str:
    """Convert an arbitrary entity or league name into a deterministic ASCII slug."""
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = _NON_ALNUM_RE.sub("_", ascii_text.lower()).strip("_")
    return slug or "unknown"


def infer_entity_type(sport_key: str) -> str:
    """Infer entity type ('player' vs 'team') from a sport/league key."""
    normalized = sport_key.strip().lower()
    if normalized.startswith(("tennis", "mma")):
        return "player"
    return "team"


def build_canonical_event_id(
    league: str,
    home_team: str,
    away_team: str,
    commence_time: datetime,
) -> str:
    """Build a deterministic canonical event identifier across all providers."""
    commence_utc = ensure_utc(commence_time)
    date_part = commence_utc.strftime("%Y-%m-%d")
    league_slug = slugify_identifier(league)
    home_slug = slugify_identifier(home_team)
    away_slug = slugify_identifier(away_team)
    return f"{league_slug}:{date_part}:{home_slug}_vs_{away_slug}"


class _NormalizerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True, allow_inf_nan=False)


class EntityAliasMapping(_NormalizerModel):
    """In-memory alias record mirroring EntityAliasRow columns."""

    entity_type: str
    source: str
    alias: str
    sport: str
    canonical_name: str


class UnresolvedEntity(_NormalizerModel):
    """Unknown entity queued for asynchronous V2 agent resolution."""

    entity_type: str
    raw_name: str
    source: str
    sport: str
    league: str | None = None
    context: dict[str, str] = Field(default_factory=dict)
    queued_at: datetime = Field(default_factory=_utc_now)


class EntityResolution(_NormalizerModel):
    """Outcome of resolving a single team/player/league name."""

    raw_name: str
    canonical_name: str
    resolved: bool
    entity_type: str
    source: str
    sport: str


class EventResolution(_NormalizerModel):
    """Outcome of resolving an event's participants and canonical ID."""

    canonical_event_id: str
    sport: str
    league: str
    home_team: str
    away_team: str
    commence_time: datetime
    home_resolved: bool
    away_resolved: bool
    unresolved: list[UnresolvedEntity] = Field(default_factory=list)

    @property
    def is_fully_resolved(self) -> bool:
        """Return True when both home and away participants resolved to aliases."""
        return self.home_resolved and self.away_resolved


class EntityNormalizer:
    """Resolves provider team/player names against entity_aliases and queues unknowns."""

    def __init__(
        self,
        aliases: Sequence[EntityAliasMapping | Mapping[str, str]] | None = None,
        *,
        lookup_fn: AliasLookupFn | None = None,
        session: AsyncSession | None = None,
        match_canonical_names: bool = True,
    ) -> None:
        self._aliases: dict[tuple[str, str, str, str], str] = {}
        self._canonical_names: dict[tuple[str, str, str], str] = {}
        self._lookup_fn = lookup_fn
        self._session = session
        self._match_canonical_names = match_canonical_names
        self._unresolved_queue: list[UnresolvedEntity] = []
        self._unresolved_keys: set[tuple[str, str, str, str]] = set()
        if aliases:
            self.add_aliases(aliases)

    def add_alias(self, mapping: EntityAliasMapping | Mapping[str, str]) -> None:
        """Register a single alias mapping in memory."""
        record = (
            mapping
            if isinstance(mapping, EntityAliasMapping)
            else EntityAliasMapping.model_validate(mapping)
        )
        self._store_alias(
            entity_type=record.entity_type,
            source=record.source,
            alias=record.alias,
            sport=record.sport,
            canonical_name=record.canonical_name,
        )

    def add_aliases(self, mappings: Sequence[EntityAliasMapping | Mapping[str, str]]) -> None:
        """Register multiple alias mappings in memory."""
        for mapping in mappings:
            self.add_alias(mapping)

    def _store_alias(
        self,
        *,
        entity_type: str,
        source: str,
        alias: str,
        sport: str,
        canonical_name: str,
    ) -> None:
        e_type = entity_type.strip().lower()
        src = source.strip().lower()
        spt = sport.strip().lower()
        self._aliases[(e_type, src, _normalize_lookup_key(alias), spt)] = canonical_name
        self._canonical_names[(e_type, _normalize_lookup_key(canonical_name), spt)] = canonical_name

    def _lookup_in_memory(
        self,
        *,
        entity_type: str,
        source: str,
        raw_clean: str,
        sport: str,
    ) -> str | None:
        e_type = entity_type.strip().lower()
        src = source.strip().lower()
        spt = sport.strip().lower()
        norm_key = _normalize_lookup_key(raw_clean)

        exact = self._aliases.get((e_type, src, norm_key, spt))
        if exact is not None:
            return exact

        wildcard = self._aliases.get((e_type, "*", norm_key, spt))
        if wildcard is not None:
            return wildcard

        if self._match_canonical_names:
            return self._canonical_names.get((e_type, norm_key, spt))
        return None

    async def _lookup_in_db(
        self,
        session: AsyncSession,
        *,
        entity_type: str,
        source: str,
        raw_clean: str,
        sport: str,
    ) -> str | None:
        norm_key = _normalize_lookup_key(raw_clean)
        stmt = (
            select(EntityAliasRow.canonical_name)
            .where(
                func.lower(EntityAliasRow.entity_type) == entity_type.strip().lower(),
                func.lower(EntityAliasRow.source).in_([source.strip().lower(), "*"]),
                func.lower(EntityAliasRow.sport) == sport.strip().lower(),
                func.lower(EntityAliasRow.alias) == norm_key,
            )
            .limit(1)
        )
        result = await session.execute(stmt)
        canonical = result.scalar_one_or_none()
        if canonical is not None:
            return canonical

        if self._match_canonical_names:
            canonical_stmt = (
                select(EntityAliasRow.canonical_name)
                .where(
                    func.lower(EntityAliasRow.entity_type) == entity_type.strip().lower(),
                    func.lower(EntityAliasRow.sport) == sport.strip().lower(),
                    func.lower(EntityAliasRow.canonical_name) == norm_key,
                )
                .limit(1)
            )
            canonical_res = await session.execute(canonical_stmt)
            return canonical_res.scalar_one_or_none()
        return None

    def _enqueue_unresolved(
        self,
        *,
        entity_type: str,
        raw_name: str,
        source: str,
        sport: str,
        league: str | None = None,
        context: dict[str, str] | None = None,
    ) -> UnresolvedEntity | None:
        dedupe_key = (
            entity_type.strip().lower(),
            source.strip().lower(),
            _normalize_lookup_key(raw_name),
            sport.strip().lower(),
        )
        if dedupe_key in self._unresolved_keys:
            return None
        self._unresolved_keys.add(dedupe_key)
        item = UnresolvedEntity(
            entity_type=entity_type.strip().lower(),
            raw_name=" ".join(raw_name.split()),
            source=source.strip().lower(),
            sport=sport.strip().lower(),
            league=league,
            context=dict(context) if context else {},
        )
        self._unresolved_queue.append(item)
        return item

    async def resolve_entity(
        self,
        raw_name: str,
        *,
        entity_type: str = "team",
        source: str,
        sport: str,
        league: str | None = None,
        session: AsyncSession | None = None,
        context: dict[str, str] | None = None,
    ) -> EntityResolution:
        """Resolve an entity alias to its canonical name or queue it if unknown."""
        raw_clean = " ".join(raw_name.split())
        canonical = self._lookup_in_memory(
            entity_type=entity_type,
            source=source,
            raw_clean=raw_clean,
            sport=sport,
        )

        if canonical is None and self._lookup_fn is not None:
            canonical = await self._lookup_fn(entity_type, source, raw_clean, sport)
            if canonical is not None:
                self._store_alias(
                    entity_type=entity_type,
                    source=source,
                    alias=raw_clean,
                    sport=sport,
                    canonical_name=canonical,
                )

        active_session = session or self._session
        if canonical is None and active_session is not None:
            canonical = await self._lookup_in_db(
                active_session,
                entity_type=entity_type,
                source=source,
                raw_clean=raw_clean,
                sport=sport,
            )
            if canonical is not None:
                self._store_alias(
                    entity_type=entity_type,
                    source=source,
                    alias=raw_clean,
                    sport=sport,
                    canonical_name=canonical,
                )

        if canonical is not None:
            return EntityResolution(
                raw_name=raw_name,
                canonical_name=canonical,
                resolved=True,
                entity_type=entity_type,
                source=source,
                sport=sport,
            )

        self._enqueue_unresolved(
            entity_type=entity_type,
            raw_name=raw_clean,
            source=source,
            sport=sport,
            league=league,
            context=context,
        )
        return EntityResolution(
            raw_name=raw_name,
            canonical_name=raw_clean,
            resolved=False,
            entity_type=entity_type,
            source=source,
            sport=sport,
        )

    async def resolve_event(
        self,
        *,
        sport: str,
        league: str,
        home_team: str,
        away_team: str,
        commence_time: datetime,
        source: str,
        entity_type: str | None = None,
        session: AsyncSession | None = None,
    ) -> EventResolution:
        """Resolve event participants and generate a canonical_event_id."""
        resolved_entity_type = entity_type or infer_entity_type(league or sport)
        commence_utc = ensure_utc(commence_time)

        home_res = await self.resolve_entity(
            home_team,
            entity_type=resolved_entity_type,
            source=source,
            sport=sport,
            league=league,
            session=session,
            context={"role": "home"},
        )
        away_res = await self.resolve_entity(
            away_team,
            entity_type=resolved_entity_type,
            source=source,
            sport=sport,
            league=league,
            session=session,
            context={"role": "away"},
        )

        unresolved: list[UnresolvedEntity] = []
        if not home_res.resolved:
            unresolved.append(
                UnresolvedEntity(
                    entity_type=resolved_entity_type,
                    raw_name=home_res.canonical_name,
                    source=source,
                    sport=sport,
                    league=league,
                    context={"role": "home"},
                )
            )
        if not away_res.resolved:
            unresolved.append(
                UnresolvedEntity(
                    entity_type=resolved_entity_type,
                    raw_name=away_res.canonical_name,
                    source=source,
                    sport=sport,
                    league=league,
                    context={"role": "away"},
                )
            )

        canonical_event_id = build_canonical_event_id(
            league=league,
            home_team=home_res.canonical_name,
            away_team=away_res.canonical_name,
            commence_time=commence_utc,
        )
        return EventResolution(
            canonical_event_id=canonical_event_id,
            sport=sport,
            league=league,
            home_team=home_res.canonical_name,
            away_team=away_res.canonical_name,
            commence_time=commence_utc,
            home_resolved=home_res.resolved,
            away_resolved=away_res.resolved,
            unresolved=unresolved,
        )

    def get_unresolved_queue(self) -> list[UnresolvedEntity]:
        """Return a snapshot of currently queued unresolved entities."""
        return list(self._unresolved_queue)

    def pop_unresolved(self) -> list[UnresolvedEntity]:
        """Drain and return all queued unresolved entities for a V2 agent resolver."""
        items = list(self._unresolved_queue)
        self._unresolved_queue.clear()
        self._unresolved_keys.clear()
        return items

    def clear_unresolved(self) -> None:
        """Clear all entries from the unresolved entity queue."""
        self._unresolved_queue.clear()
        self._unresolved_keys.clear()
