import csv
import io
import zipfile

import pytest
from pydantic import ValidationError

from licita_bench import bulk
from licita_bench.contracts import assemble
from licita_bench.profile import silver

BASE = {
    "CodigoExterno": "1-1-LE25",
    "Nombre": "Reparación de veredas, comuna de Ñuñoa",
    "Descripcion": "Contratación de “obras menores” por 90 días",
    "NombreOrganismo": "I. Municipalidad de Ñuñoa",
    "RegionUnidad": "Región Metropolitana de Santiago",
    "Tipo": "LE",
    "Estado": "Adjudicada",
    "Obras": "2",
    "FechaPublicacion": "2025-03-04 10:00:00.000",
    "FechaCierre": "2025-03-14 15:00:00.000",
    "TiempoDuracionContrato": "90",
    "UnidadTiempoDuracionContrato": "2",
    "CriteriosEvaluacion": "Precio ; AwardCriteria.Text5 ; Plazo de Entrega ; AwardPRECriteria.Text6",
    "NumeroOferentes": "2",
    "Correlativo": "1",
    "CodigoProductoONU": "72141100",
    "Rubro1": "SERVICIOS DE CONSTRUCCIÓN Y MANTENIMIENTO",
    "Descripcion linea Adquisicion": "Reparación veredas",
    "Cantidad": "1",
    "RutProveedor": "76.111.111-1",
    "NombreProveedor": "Constructora A",
    "Estado Oferta": "Aceptada",
    "Oferta seleccionada": "Seleccionada",
    "Valor Total Ofertado": "1000000",
}


def rows_to_zip(tmp_path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(BASE), delimiter=";", quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows(rows)
    path = tmp_path / "lic-2025-3.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("lic_2025-3.csv", buf.getvalue().encode("cp1252").replace(bytes([0xA7]), bytes([0x81])))
    return path


def load(tmp_path, rows):
    reader, bad = bulk.iter_rows(rows_to_zip(tmp_path, rows))
    return list(assemble(reader)), bad


def test_cp1252_text_round_trips_and_undefined_bytes_are_counted(tmp_path):
    # Real files carry fragments like b"V\xc1\x81LVULA". The cp1252 byte for "§" (0xA7) marks where 0x81 goes.
    tenders, bad = load(tmp_path, [BASE | {"Descripcion linea Adquisicion": "V§LVULA §"}])
    assert tenders[0].name == "Reparación de veredas, comuna de Ñuñoa"
    assert "“obras menores”" in tenders[0].description
    assert tenders[0].items[0].description == "V�LVULA �"
    assert bad == 2


def test_rows_fold_into_tenders_items_and_offers(tmp_path):
    losing = BASE | {"RutProveedor": "76.222.222-2", "NombreProveedor": "B", "Oferta seleccionada": "No Seleccionada"}
    rejected = losing | {"RutProveedor": "76.333.333-3", "Estado Oferta": "Rechazada"}
    line2 = BASE | {"Correlativo": "2", "Rubro1": "ARTÍCULOS PARA ESTRUCTURAS, OBRAS Y CONSTRUCCIONES"}
    other = BASE | {"CodigoExterno": "2-2-L125", "Obras": "0"}
    tenders, _ = load(tmp_path, [BASE, losing, rejected, line2, other])

    assert [t.code for t in tenders] == ["1-1-LE25", "2-2-L125"]
    first = tenders[0]
    assert [len(i.offers) for i in first.items] == [3, 1]
    offers = first.items[0].offers
    assert [(o.accepted, o.selected) for o in offers] == [(True, True), (True, False), (False, False)]
    assert first.rubros == ["ARTÍCULOS PARA ESTRUCTURAS, OBRAS Y CONSTRUCCIONES", "SERVICIOS DE CONSTRUCCIÓN Y MANTENIMIENTO"]
    assert first.is_works and not tenders[1].is_works


def test_portal_quirks_are_parsed_at_the_boundary(tmp_path):
    row = BASE | {
        "Nombre": "Insumos dentales - Readjudicada en Id 4375-43-R125",
        "RegionUnidad": "Región del Libertador General Bernardo O’Higgins",
    }
    (tender,), _ = load(tmp_path, [row])
    assert tender.evaluation_criteria == ["Precio", "Plazo de Entrega"]
    assert tender.readjudicated_as == "4375-43-R125"
    assert tender.buyer_region == "Libertador General Bernardo O'Higgins"
    assert tender.duration_months == 3.0


@pytest.mark.parametrize(
    ("raw", "region"),
    [
        ("Región del Biobío ", "Biobío"),
        ("Región del Ñuble", "Ñuble"),
        ("Región de los Lagos ", "Los Lagos"),
        ("Región de Los Ríos", "Los Ríos"),
        ("Región Aysén del General Carlos Ibáñez del Campo", "Aysén del General Carlos Ibáñez del Campo"),
        ("Región de Magallanes y de la Antártica", "Magallanes y de la Antártica Chilena"),
        ("Extranjero", None),
    ],
)
def test_region_names_canonicalize(tmp_path, raw, region):
    (tender,), _ = load(tmp_path, [BASE | {"RegionUnidad": raw}])
    assert tender.buyer_region == region


@pytest.mark.parametrize(
    ("amount", "unit", "months"),
    [("24", "4", 24.0), ("3", "3", None), ("24", "1", None), ("0", "4", None), ("-1", "2", None), ("12", "", None)],
)
def test_duration_units_convert_to_months(tmp_path, amount, unit, months):
    row = BASE | {"TiempoDuracionContrato": amount, "UnidadTiempoDuracionContrato": unit}
    (tender,), _ = load(tmp_path, [row])
    assert tender.duration_months == months


def test_unknown_category_breaks_the_contract(tmp_path):
    with pytest.raises(ValidationError):
        load(tmp_path, [BASE | {"Rubro1": "CATEGORÍA NUEVA"}])


def test_silver_profile_comes_from_structured_fields(tmp_path):
    (tender,), _ = load(tmp_path, [BASE])
    profile = silver(tender)
    assert profile.is_works and profile.region == "Metropolitana de Santiago" and profile.duration_months == 3.0
