"""The extraction target, and the silver labels the portal already gives us for free.

The LLM reads only a tender's name and description. Every field of TenderProfile
also exists as a structured portal field, so each prediction can be scored
without hand labels. Silver labels are not ground truth: `region` is the buying
unit's region, not necessarily where the work happens, and `duration_months` is
often set in the attached bases, not in the description. The human audit
(`bench/audit.jsonl`) measures how often silver disagrees with the text.
"""

from pydantic import BaseModel, Field

from licita_bench.contracts import Region, Rubro, Tender


class TenderProfile(BaseModel):
    is_works: bool = Field(description="True if the tender contracts public works (obra pública): construction, repair or civil works, not goods or ordinary services.")
    rubros: list[Rubro] = Field(description="Every ChileCompra top-level category (rubro) the purchased items belong to.")  # type: ignore[valid-type]
    region: Region | None = Field(description="The Chilean region of the buying unit, or null if the text does not say.")  # type: ignore[valid-type]
    duration_months: float | None = Field(description="Contract duration in months, or null if the text does not state one.")


def silver(tender: Tender) -> TenderProfile:
    return TenderProfile(
        is_works=tender.is_works,
        rubros=tender.rubros,
        region=tender.buyer_region,
        duration_months=tender.duration_months,
    )


class BenchItem(BaseModel):
    """One benchmark row: what the model sees, and the silver profile it is scored against."""

    code: str
    name: str
    description: str
    silver: TenderProfile

    @classmethod
    def of(cls, tender: Tender) -> "BenchItem":
        return cls(code=tender.code, name=tender.name, description=tender.description, silver=silver(tender))
