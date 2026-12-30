import asyncio
from alfred.config import AlfredConfig
from alfred.core.models import ClusterState 
from alfred.core.vault_ops import vault_read
from alfred.daemons.consolidator import ConsolidatorDaemon 
from alfred.store.state import StateStore



MACHINE = {
    "learn/g0.md": "type: note",
    "note/g1.md": "type: topic",
    "note/g2.md": "generated_by: llm",
} 
PERSONS = {
    "note/h0.md": "status: active",
    "note/h1.md": "type: note", 
    "note/h2.md": "status: final", 
    "note/h3.md": "status: draft", 
    "note/h4.md": "status: superseded",  
} 



def run(tmp_path, monkeypatch, files):
    vault = tmp_path / "vault"  
    for rel, extra in files.items():  
        page = vault / rel
        page.parent.mkdir(parents=True, exist_ok=True)  
        page.write_text(f"---\nname: {page.stem}\n{extra}\n---\nBODY-{page.stem}\n")  
    state = StateStore(tmp_path / "state.json")
    state.load() 
    cfg = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data")
    daemon = ConsolidatorDaemon(cfg, state, asyncio.Queue())  
    prompts = [] 
    def complete(system, prompt, **kwargs): 
        prompts.append(prompt)  
        return "## Insight\nok" 
    monkeypatch.setattr("alfred.daemons.consolidator.complete", complete) 
    cluster = ClusterState(cluster_id=1, label=["alpha"], member_files=list(files))
    result = asyncio.run(daemon._synthesize_cluster(cluster, vault))
    return vault, result, prompts  



def test_mixed_cluster(tmp_path, monkeypatch): 
    files = {**MACHINE, **PERSONS} 
    vault, result, prompts = run(tmp_path, monkeypatch, files)
    assert len(prompts) == 1 
    used = [r for r in files if "BODY-" + r[-5:-3] in prompts[0]]
    assert used == list(PERSONS)
    sources = vault_read(vault, result)["frontmatter"]["cluster_sources"] 
    assert sources == [f"[[{r[:-3]}]]" for r in PERSONS]
    status = [vault_read(vault, r)["frontmatter"].get("status") for r in files] 
    kept = ["final", "draft", "superseded"] 
    assert status == [None] * 3 + ["absorbed"] * 2 + kept  



def test_only_machine(tmp_path, monkeypatch):  
    vault, result, prompts = run(tmp_path, monkeypatch, MACHINE) 
    assert (result, prompts) == ("", []) 
    assert not (vault / "synthesis").exists()  
