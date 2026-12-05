"""提取课程项目分析用表，保留原归档。附带 SHA-256 时先核对整包。"""
import hashlib
import sys
import tarfile
from pathlib import Path, PurePosixPath


def extract(source, version):
    root = Path(__file__).resolve().parent / "输入" / version
    root.mkdir(parents=True, exist_ok=True)
    checksum = Path(str(source) + ".sha256")
    if checksum.exists():
        expected = checksum.read_text(encoding="utf-8-sig").split()[0]
        sha = hashlib.sha256()
        with source.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                sha.update(block)
        if sha.hexdigest() != expected.lower():
            raise ValueError("SHA-256 mismatch")
        print("SHA256", sha.hexdigest(), flush=True)
    suites = set()
    total_files = 0
    saved = 0
    final_cp = {}
    prefix = "acl_" + version + "_full_"
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            matches = [i for i, p in enumerate(parts) if p.startswith(prefix)]
            if not member.isfile() or not matches:
                continue
            suite_index, = matches
            suites.add(parts[suite_index])
            if len(suites) != 1:
                raise ValueError("Multiple full suites in the same archive; extract them separately")
            rel = parts[suite_index+1:]
            total_files += 1
            if len(rel) == 4 and rel[1] == "training" and rel[3] == "model_1999.pt":
                final_cp[rel[0]] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
            keep = (len(rel) == 1 and rel[0] in ("console.log","exit-code.txt","final_comparison.csv")
                    or len(rel) == 2 and rel[1] in ("config.json","curriculum.csv","target_curve.csv","motion_budget.csv","baseline_alignment.json")
                    or len(rel) == 3 and rel[1] == "old_protocol" and rel[2] in ("per_environment.csv","metrics.csv","protocol.json"))
            if keep:
                if any(p in ("..",".") or ":" in p or "\\" in p for p in rel):
                    raise ValueError("Unexpected archive path")
                dest = root.joinpath(*rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.extractfile(member).read())
                saved += 1
    print("SUITE", suites, "FILES", total_files, "SAVED", saved, "FINAL_CHECKPOINT_SHA256", final_cp, flush=True)
    import json
    for method, sha in final_cp.items():
        assert json.loads((root/method/"old_protocol/protocol.json").read_text())["checkpoint_sha256"] == sha
    assert (root/"exit-code.txt").read_text().strip() == "0" and "ACL_SUITE_PASS" in (root/"console.log").read_text(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    extract(Path(sys.argv[1]),sys.argv[2])
