import json
from pipelines import campaign_rag as rag


def test_diagnostics(tmp_path):
    rag.main(tmp_path)
    for stage in rag.STAGES:
        path = tmp_path / (stage+"_synthetic")
        result = json.loads((path/"result.json").read_text())
        assert result["status"]=="completed" and not result["comparison_complete"]
        assert (path/"diagnostic.png").stat().st_size > 0
    claims = rag.pd.read_csv(tmp_path/"RAG_TYPED_NUMBERS_synthetic/claims.csv")
    assert claims.typed.equals(claims.expected)
    assert claims[claims.kind=="unit"].literal.any()
    cases = rag.pd.read_csv(tmp_path/"RAG_ABSTENTION_synthetic/cases.csv")
    assert cases.groupby("query").partition.nunique().max()==1
    assert cases[cases.category=="oem_violation"].invalid.all()
    assert not cases[cases.category=="supported"].invalid.any()
    assert rag.revision(dict(text="Superseded Draft",doc_id="renamed"))=="withdrawn"
    assert rag.revision(dict(text="Unknown",doc_id="renamed"))=="unverified"
