"""Асинхронні unit-тести для протеомного MCP-сервера (з урахуванням tools_legacy.py).

Запуск:
    python test_mcp_server.py
або:
    pytest test_mcp_server.py -v
"""

import asyncio
import json
from collections.abc import Iterable
from mcp.types import TextContent
import pytest
import logging

from mcp_server import mcp


async def call_tool(name: str, args: dict) -> str:
    """Викликає MCP-інструмент незалежно від формату відповіді версії SDK."""
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    if isinstance(blocks, str):
        return blocks
    if isinstance(blocks, dict):
        return json.dumps(blocks, ensure_ascii=False)
    if isinstance(blocks, Iterable):
        first = next(iter(blocks), None)
        if first is None:
            return ""
        return first.text if isinstance(first, TextContent) else str(first)
    return str(blocks)


async def assert_tool_rejects(name: str, args: dict) -> str:
    """Перевіряє, що інструмент відхиляє невалідні вхідні дані.

    Враховує обидва рівні перевірки:
    - FastMCP відхиляє невалідний Literal/тип (піднімає ToolError);
    - Pydantic args_schema у tools_legacy.py (повертається JSON з полем 'error').
    """
    mcp_logger = logging.getLogger("mcp_server")
    prev_disabled = mcp_logger.disabled
    mcp_logger.disabled = True
    try:
        raw = await call_tool(name, args)
    except Exception as exc:
        return str(exc)
    finally:
        mcp_logger.disabled = prev_disabled
        
    data = json.loads(raw)
    assert "error" in data, f"Очікувалась помилка для {name}({args}), але отримано: {data}"
    return data["error"]


async def read_resource_text(uri: str) -> str:
    """Зчитує текст MCP-ресурсу незалежно від типу повернутого об'єкта."""
    contents = await mcp.read_resource(uri)
    first = list(contents)[0]
    raw = first.content if hasattr(first, "content") else first
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


@pytest.mark.asyncio
async def test_1_list_tools():
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    expected = {
        "parse_uniprot_accession",
        "digest_protein_sequence",
        "calculate_peptide_mz",
        "predict_peptide_properties",
        "submit_ms_database_search",
    }
    assert expected.issubset(names), f"Відсутні інструменти: {expected - names}"
    for tool in tools:
        assert tool.description and len(tool.description.strip()) > 20, (
            f"Інструмент {tool.name} має надто короткий docstring"
        )
    print("TEST 1 PASS — list_tools (5 tools + docstrings)")


@pytest.mark.asyncio
async def test_2_parse_uniprot_valid():
    raw = await call_tool(
        "parse_uniprot_accession",
        {"accession": "P04637-2", "allow_isoform": True},
    )
    data = json.loads(raw)
    assert data["valid"] is True
    assert data["canonical_accession"] == "P04637"
    assert data["isoform"] == "2"
    assert data["fasta_url"] == "https://rest.uniprot.org/uniprotkb/P04637-2.fasta"
    print("TEST 2 PASS — parse_uniprot_accession(P04637-2)")


@pytest.mark.asyncio
async def test_3_parse_uniprot_validation_errors():
    await assert_tool_rejects("parse_uniprot_accession", {"accession": "INVALID_999"})
    refseq_err = await assert_tool_rejects("parse_uniprot_accession", {"accession": "NP_000537"})
    assert "RefSeq" in refseq_err or "Ensembl" in refseq_err
    await assert_tool_rejects(
        "parse_uniprot_accession",
        {"accession": "P04637-2", "allow_isoform": False},
    )
    print("TEST 3 PASS — parse_uniprot_accession(invalid, RefSeq, isoform=False) -> error")


@pytest.mark.asyncio
async def test_4_digest_protein_trypsin_and_lysc():
    data = json.loads(
        await call_tool(
            "digest_protein_sequence",
            {
                "sequence": "MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFK",
                "protease": "trypsin",
                "missed_cleavages": 0,
                "min_peptide_length": 6,
                "max_peptide_length": 30,
            },
        )
    )
    assert data["protease"] == "trypsin"
    assert data["total_ms_ready_peptides"] == 2
    assert data["peptides"] == ["WVTFISLLLLFSSAYSR", "SEVAHR"]

    lysc = json.loads(
        await call_tool(
            "digest_protein_sequence",
            {
                "sequence": "AAAAAKPVVVVVKLLLLL",
                "protease": "lys_c",
                "missed_cleavages": 0,
                "min_peptide_length": 5,
            },
        )
    )
    assert lysc["protease"] == "lys_c"
    assert "AAAAAK" in lysc["peptides"]
    print("TEST 4 PASS — digest_protein_sequence(trypsin & lys_c)")


@pytest.mark.asyncio
async def test_5_digest_invalid_inputs():
    await assert_tool_rejects(
        "digest_protein_sequence",
        {"sequence": "MKWVTFISLLLLFSSAYSR", "protease": "pepsin_unknown"},
    )
    await assert_tool_rejects(
        "digest_protein_sequence",
        {"sequence": "MKWVTFISLLLLFSSAYSR", "missed_cleavages": 5},
    )
    invalid_aa_err = await assert_tool_rejects(
        "digest_protein_sequence",
        {"sequence": "AAAAAKPBBBBBKCCCCC", "protease": "lys_c"},
    )
    assert "B" in invalid_aa_err
    print("TEST 5 PASS — digest_protein_sequence(invalid protease / missed_cleavages / AA 'B') -> error")


@pytest.mark.asyncio
async def test_6_calculate_peptide_mz_with_mods():
    base = json.loads(
        await call_tool(
            "calculate_peptide_mz",
            {"peptide": "ACDEFGHIK", "charge_state": 2},
        )
    )
    assert base["charge_state"] == "+2"
    assert abs(base["neutral_monoisotopic_mass_da"] - 1018.4542) < 1e-3
    assert abs(base["mz"] - 510.2344) < 1e-3

    modded = json.loads(
        await call_tool(
            "calculate_peptide_mz",
            {
                "peptide": "ACDEFGHIK",
                "charge_state": 2,
                "modifications": {"C_carbamidomethyl": 1},
            },
        )
    )
    assert abs(modded["neutral_monoisotopic_mass_da"] - 1075.4757) < 1e-3
    assert modded["applied_modifications"] == {"C_carbamidomethyl": 1}

    # Немає залишку M у ACDEFGHIK — має спрацювати model_validator у PeptideMzInput
    await assert_tool_rejects(
        "calculate_peptide_mz",
        {"peptide": "ACDEFGHIK", "charge_state": 2, "modifications": {"M_oxidation": 1}},
    )
    # Заряд за межами 1–6
    await assert_tool_rejects(
        "calculate_peptide_mz",
        {"peptide": "ACDEFGHIK", "charge_state": 9},
    )
    print("TEST 6 PASS — calculate_peptide_mz(base, C_carbamidomethyl, validators)")


@pytest.mark.asyncio
async def test_7_predict_peptide_properties():
    data = json.loads(
        await call_tool(
            "predict_peptide_properties",
            {"peptide": "AAVEEGIVLGGGCALLR", "buffer_ph": 7.4},
        )
    )
    assert abs(data["isoelectric_point_pI"] - 4.26) < 0.05
    assert "net_charge_at_pH_7.4" in data
    assert abs(data["gravy_index"] - 1.124) < 1e-3
    print("TEST 7 PASS — predict_peptide_properties(AAVEEGIVLGGGCALLR)")


@pytest.mark.asyncio
async def test_8_submit_ms_search_valid_simulation():
    data = json.loads(
        await call_tool(
            "submit_ms_database_search",
            {
                "peptide": "AAVEEGIVLGGGCALLR",
                "database": "SwissProt_Bacteria",
                "precursor_tolerance_ppm": 5.0,
                "estimated_cost_usd": 4.2,
            },
        )
    )
    msg = data["result"]
    assert "SIMULATION / QUEUED" in msg
    assert "SwissProt_Bacteria" in msg
    assert "$4.20" in msg
    print("TEST 8 PASS — submit_ms_database_search(valid simulation)")


@pytest.mark.asyncio
async def test_9_submit_ms_search_invalid_inputs():
    await assert_tool_rejects(
        "submit_ms_database_search",
        {"peptide": "AAVEEGIVLGGGCALLR", "database": "UNKNOWN_DB"},
    )
    await assert_tool_rejects(
        "submit_ms_database_search",
        {
            "peptide": "AAVEEGIVLGGGCALLR",
            "database": "SwissProt_Bacteria",
            "precursor_tolerance_ppm": 150.0,
        },
    )
    await assert_tool_rejects(
        "submit_ms_database_search",
        {"peptide": "AA123!", "database": "SwissProt_Bacteria"},
    )
    print("TEST 9 PASS — submit_ms_database_search(invalid inputs) -> error")


@pytest.mark.asyncio
async def test_10_resources_and_prompts():
    resources = await mcp.list_resources()
    uris = {str(r.uri) for r in resources}
    assert "proteomics://proteases" in uris
    assert "proteomics://modifications" in uris

    proteases = json.loads(await read_resource_text("proteomics://proteases"))
    assert "trypsin" in proteases and "lys_c" in proteases

    mods = json.loads(await read_resource_text("proteomics://modifications"))
    assert mods["supported_modifications"]["C_carbamidomethyl"]["delta_mass_da"] == 57.02146
    assert mods["constants_da"]["proton_mass"] == 1.00728

    prompts = await mcp.list_prompts()
    assert "proteomics_report" in [p.name for p in prompts]

    rendered = await mcp.get_prompt(
        "proteomics_report",
        {
            "peptide": "AAVEEGIVLGGGCALLR",
            "properties_summary": "pI=4.26, GRAVY=1.124",
            "ms_status": "[SIMULATION / QUEUED]",
            "tone": "scientific",
        },
    )
    text = "\n".join(
        m.content.text if isinstance(m.content, TextContent) else str(m.content)
        for m in rendered.messages
    )
    assert "AAVEEGIVLGGGCALLR" in text and "SIMULATION / QUEUED" in text
    print("TEST 10 PASS — list/read resources + list/get prompt")


async def main() -> None:
    tests = [
        test_1_list_tools,
        test_2_parse_uniprot_valid,
        test_3_parse_uniprot_validation_errors,
        test_4_digest_protein_trypsin_and_lysc,
        test_5_digest_invalid_inputs,
        test_6_calculate_peptide_mz_with_mods,
        test_7_predict_peptide_properties,
        test_8_submit_ms_search_valid_simulation,
        test_9_submit_ms_search_invalid_inputs,
        test_10_resources_and_prompts,
    ]
    for test_fn in tests:
        await test_fn()
    print(f"\nУсі {len(tests)} MCP unit-тестів успішно пройдено!")


if __name__ == "__main__":
    asyncio.run(main())