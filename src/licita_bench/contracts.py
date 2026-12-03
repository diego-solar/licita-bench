"""Typed contracts for one bulk row grain: tender x line item x offer.

A bulk row repeats tender fields on every line item and every offer. `assemble`
folds rows back into one Tender per `CodigoExterno`, and the validators here are
where raw portal quirks are parsed once, at the boundary.
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import datetime
from importlib.resources import files
from typing import Literal

from pydantic import BaseModel, Field

REGIONS = (
    "Arica y Parinacota",
    "Tarapacá",
    "Antofagasta",
    "Atacama",
    "Coquimbo",
    "Valparaíso",
    "Metropolitana de Santiago",
    "Libertador General Bernardo O'Higgins",
    "Maule",
    "Ñuble",
    "Biobío",
    "La Araucanía",
    "Los Ríos",
    "Los Lagos",
    "Aysén del General Carlos Ibáñez del Campo",
    "Magallanes y de la Antártica Chilena",
)
Region = Literal[REGIONS]  # type: ignore[valid-type]

RUBROS: tuple[str, ...] = tuple(
    line for line in files("licita_bench").joinpath("rubros.txt").read_text("utf-8").splitlines() if line
)
Rubro = Literal[RUBROS]  # type: ignore[valid-type]

# UnidadTiempoDuracionContrato codes, inferred from 2025-3: code 4 carries
# 12/24/36 with "N meses" in the text, code 2 carries 30/60/90/120 with "N dias".
# Codes 1 and 3 have no text evidence yet, so they stay unmapped (null).
MONTHS_PER_UNIT = {"2": 1 / 30, "4": 1.0}

# The portal leaks unrendered template keys into CriteriosEvaluacion.
TEMPLATE_JUNK = re.compile(r"^Award(PRE)?Criteria\.Text\d+$")
READJUDICATED = re.compile(r"Readjudicada en Id\s+(\S+)", re.IGNORECASE)


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


_REGION_KEYS = {_fold(r).split(" del ")[0].split(" y ")[0]: r for r in REGIONS}
_REGION_KEYS["higgins"] = REGIONS[7]
_REGION_KEYS["aysen"] = REGIONS[14]


def parse_region(raw: str) -> str | None:
    folded = _fold(raw.strip())
    for key, region in _REGION_KEYS.items():
        if key in folded:
            return region
    return None


def parse_duration_months(amount: str, unit: str) -> float | None:
    try:
        value = float(amount)
    except ValueError:
        return None
    if value <= 0 or unit not in MONTHS_PER_UNIT:
        return None
    return round(value * MONTHS_PER_UNIT[unit], 2)


def parse_criteria(raw: str) -> list[str]:
    parts = (p.strip() for p in raw.split(";"))
    return [p for p in parts if p and not TEMPLATE_JUNK.match(p)]


def _date(raw: str) -> datetime | None:
    return datetime.fromisoformat(raw) if raw.strip() else None


def _number(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return None


class Offer(BaseModel):
    supplier_rut: str
    supplier_name: str
    accepted: bool
    selected: bool
    total_offered: float | None


class LineItem(BaseModel):
    line: int
    unspsc: str
    rubro: Rubro  # type: ignore[valid-type]
    description: str
    quantity: float | None
    offers: list[Offer] = Field(default_factory=list)


class Tender(BaseModel):
    code: str
    name: str
    description: str
    buyer: str
    buyer_region: Region | None  # type: ignore[valid-type]
    tender_type: str
    status: str
    is_works: bool
    published_at: datetime | None
    closes_at: datetime | None
    duration_months: float | None
    evaluation_criteria: list[str]
    readjudicated_as: str | None
    n_bidders: int | None
    items: list[LineItem]

    @property
    def rubros(self) -> list[str]:
        return sorted({i.rubro for i in self.items})


def _tender(row: dict[str, str]) -> Tender:
    readj = READJUDICATED.search(row["Nombre"])
    return Tender(
        code=row["CodigoExterno"],
        name=row["Nombre"].strip(),
        description=row["Descripcion"].strip(),
        buyer=row["NombreOrganismo"].strip(),
        buyer_region=parse_region(row["RegionUnidad"]),
        tender_type=row["Tipo"],
        status=row["Estado"],
        is_works=row["Obras"] == "2",
        published_at=_date(row["FechaPublicacion"]),
        closes_at=_date(row["FechaCierre"]),
        duration_months=parse_duration_months(row["TiempoDuracionContrato"], row["UnidadTiempoDuracionContrato"]),
        evaluation_criteria=parse_criteria(row["CriteriosEvaluacion"]),
        readjudicated_as=readj.group(1) if readj else None,
        n_bidders=int(row["NumeroOferentes"]) if row["NumeroOferentes"].isdigit() else None,
        items=[],
    )


def assemble(rows: Iterable[dict[str, str]]) -> Iterator[Tender]:
    """Fold bulk rows into Tenders. Rows for one tender are contiguous in the files."""
    current: Tender | None = None
    items: dict[str, LineItem] = {}
    for row in rows:
        if current is None or row["CodigoExterno"] != current.code:
            if current is not None:
                yield current.model_copy(update={"items": list(items.values())})
            current, items = _tender(row), {}
        key = row["Correlativo"]
        if key not in items:
            items[key] = LineItem(
                line=int(key),
                unspsc=row["CodigoProductoONU"],
                rubro=row["Rubro1"].strip(),
                description=row["Descripcion linea Adquisicion"].strip(),
                quantity=_number(row["Cantidad"]),
            )
        if row["RutProveedor"].strip():
            items[key].offers.append(
                Offer(
                    supplier_rut=row["RutProveedor"].strip(),
                    supplier_name=row["NombreProveedor"].strip(),
                    accepted=row["Estado Oferta"] == "Aceptada",
                    selected=row["Oferta seleccionada"] == "Seleccionada",
                    total_offered=_number(row["Valor Total Ofertado"]),
                )
            )
    if current is not None:
        yield current.model_copy(update={"items": list(items.values())})
