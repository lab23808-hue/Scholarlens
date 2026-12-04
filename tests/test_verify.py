from core.adapters.fakes import FakeLLM, FakeNLI
from core.domain import Evidence
from core.ingest.schema import Provenance
from core.verify.citation import CitationVerifier, numbers_grounded, split_claims


def _ev(eid, text):
    return Evidence(id=eid, text=text, provenance=Provenance(paper_id="p", block_id=eid))


def test_split_claims_extracts_citations():
    ans = "YaRN reaches lower perplexity at 128K [e2]. NTK needs no fine-tuning [e3]."
    claims = split_claims(ans)
    assert len(claims) == 2
    assert claims[0].eids == ["e2"]
    assert "[e2]" not in claims[0].text


def test_split_claims_multi_citation():
    claims = split_claims("Both methods work well [e1, e2].")
    assert claims[0].eids == ["e1", "e2"]


def test_numbers_grounded():
    assert numbers_grounded("accuracy is 92.1", "we report 92.1 accuracy")
    assert not numbers_grounded("accuracy is 99.9", "we report 92.1 accuracy")
    assert numbers_grounded("no numbers here", "anything")


async def test_verifier_marks_supported_and_unsupported():
    evidence = {
        "e1": _ev("e1", "YaRN reaches lower perplexity at 128K context length"),
        "e2": _ev("e2", "The weather is sunny today"),
    }
    answer = "YaRN reaches lower perplexity at 128K [e1]. YaRN was invented by aliens [e2]."
    verifier = CitationVerifier(FakeNLI(), threshold=0.6)
    result = await verifier.verify(answer, evidence)
    assert result.claims[0].supported is True
    assert result.claims[1].supported is False
    assert 0.0 < result.trust < 1.0
    assert result.claims[0].span is not None


async def test_verifier_rewrites_unsupported_claim():
    evidence = {"e1": _ev("e1", "YaRN reaches lower perplexity at 128K")}
    answer = "YaRN was invented by aliens in 1950 [e1]."
    # LLM 重写成与证据吻合的句子
    llm = FakeLLM(responses=["YaRN reaches lower perplexity at 128K"])
    verifier = CitationVerifier(FakeNLI(), llm, threshold=0.6)
    result = await verifier.verify(answer, evidence)
    assert "aliens" not in result.claims[0].text
    assert result.claims[0].supported is True


# ---- 第 9 天：V1–V6 ----


def test_v1_citation_after_cjk_period_belongs_to_previous_sentence():
    claims = split_claims("YaRN 只需 400 步。[e1] PI 需要 1000 步。[e2]")
    assert [c.eids for c in claims] == [["e1"], ["e2"]]


def test_v1_markdown_lists_headings_and_paper_refs():
    ans = (
        "# 标题\n\n**1. RULER（参考文献 [3]）**\n"
        "- **Hardware:**\n"
        "  - Uses 32 A100 GPUs [e6].\n"
        "- CAG cites [3] for the 32K claim [e2].\n"
        "对比如下：\n"
    )
    claims = split_claims(ans)
    assert [c.text for c in claims] == ["Uses 32 A100 GPUs.", "CAG cites [3] for the 32K claim."]
    assert [c.eids for c in claims] == [["e6"], ["e2"]]


def test_v1_list_item_with_one_trailing_citation_covers_all_sentences():
    claims = split_claims("- PI uses 1000 steps by default. The baseline uses 10000 steps [e6].")
    assert [c.eids for c in claims] == [["e6"], ["e6"]]


def test_v1_table_block_is_one_claim_and_inherits_next_citation():
    ans = "| Method | PPL |\n|---|---|\n| YaRN | 2.37 |\n(Perplexity on PG19.) [e1]"
    claims = split_claims(ans)
    assert len(claims) == 2 and claims[0].text.startswith("| Method | PPL |")
    assert claims[0].eids == ["e1"]


def test_v2_number_normalization_and_exclusions():
    ev = "ppl 3.2 at 128k with 1000 steps, +12 % and 10^3; Llama2 7B: 8.08"
    assert numbers_grounded("perplexity 3.20 at 128K", ev)
    assert numbers_grounded("1,000 steps", ev)
    assert numbers_grounded("提升 12%，需要 10^{3} 步", ev)
    assert numbers_grounded("Llama 2 7B 为 8.08", ev)
    assert numbers_grounded("见 Table 6 与 Figure 3（2023）[5]", ev)  # 编号、年份、文献号不比
    assert not numbers_grounded("rank=8 gives 11.44", "rank 8: 11.45")


async def test_v3_judge_parses_labels_and_old_numbers():
    from core.adapters.llm_nli import parse_judgement

    assert parse_judgement('{"label": "supported"}') == 1.0
    assert parse_judgement('{"label": "partial"}') == 0.5
    assert parse_judgement('{"label": "unsupported"}') == 0.0
    assert parse_judgement("0.9") == 0.9
    assert parse_judgement("???") == 0.0


async def test_v3_multi_citation_judged_against_all_cited_evidence():
    evidence = {
        "e1": _ev("e1", "YaRN needs 400 steps"),
        "e2": _ev("e2", "PI needs 1000 steps"),
    }
    verifier = CitationVerifier(FakeNLI(), threshold=0.6)
    answer = "YaRN needs 400 steps and PI needs 1000 steps [e1][e2]."
    result = await verifier.verify(answer, evidence)
    assert result.claims[0].supported is True


async def test_v1_invalid_eids_counted():
    verifier = CitationVerifier(FakeNLI(), threshold=0.6)
    result = await verifier.verify("YaRN works [e9].", {"e1": _ev("e1", "YaRN works")})
    assert result.invalid_citations == 1
    assert result.claims[0].invalid_eids == ["e9"]


async def test_v5_rewrite_written_back_into_answer():
    evidence = {"e1": _ev("e1", "YaRN reaches lower perplexity at 128K")}
    answer = "开头说明。\nYaRN was invented by aliens [e1].\n结尾。"
    llm = FakeLLM(responses=["YaRN reaches lower perplexity at 128K.", '{"facts": []}'])
    verifier = CitationVerifier(FakeNLI(), llm, threshold=0.6)
    result = await verifier.verify(answer, evidence)
    assert result.answer_raw == answer
    assert "aliens" not in result.answer
    assert "YaRN reaches lower perplexity at 128K [e1]." in result.answer
    assert result.answer.startswith("开头说明。\n") and result.answer.endswith("\n结尾。")
    assert result.claims[1].raw == "YaRN was invented by aliens."


async def test_v5_rewrite_can_be_disabled():
    evidence = {"e1": _ev("e1", "YaRN reaches lower perplexity at 128K")}
    llm = FakeLLM(responses=["YaRN reaches lower perplexity at 128K"])
    verifier = CitationVerifier(FakeNLI(), llm, threshold=0.6, rewrite=False)
    result = await verifier.verify("YaRN was invented by aliens [e1].", evidence)
    assert result.answer_raw is None and result.claims[0].supported is False


async def test_v6_uncited_facts_count_against_trust():
    evidence = {"e1": _ev("e1", "YaRN reaches lower perplexity at 128K")}
    answer = (
        "YaRN reaches lower perplexity at 128K [e1]. PI needs 1000 steps. "
        "The evidence does not report GPU hours."
    )
    llm = FakeLLM(responses=['{"facts": [1]}'])
    verifier = CitationVerifier(FakeNLI(), llm, threshold=0.6)
    result = await verifier.verify(answer, evidence)
    labels = [c.label for c in result.claims]
    assert labels == ["supported", "uncited_fact", "uncited_other"]
    assert result.trust == 0.5 and result.trust_cited == 1.0
    assert result.missing_citation == 0.5
    assert len(llm.calls) == 1  # 「没有报告」这句被规则排除，只送 1 句给小模型


def test_v2_number_words_in_evidence():
    assert numbers_grounded("只加 1 或 2 个起始 token 不够", "introducing merely one or two tokens")
    assert not numbers_grounded("加 3 个", "one or two tokens")


def test_v1_author_initials_not_split():
    claims = split_claims("- Authors: S. Chen, S. Wong, L. Chen, and Y. Tian [e0].")
    assert len(claims) == 1 and claims[0].eids == ["e0"]


def test_v1_colon_lead_in_with_citation_passes_eids_on():
    claims = split_claims(
        "LongRoPE summarizes the progression: [e0]\n- PI interpolates.\n- YaRN groups."
    )
    assert [c.text for c in claims] == ["PI interpolates.", "YaRN groups."]
    assert [c.eids for c in claims] == [["e0"], ["e0"]]
