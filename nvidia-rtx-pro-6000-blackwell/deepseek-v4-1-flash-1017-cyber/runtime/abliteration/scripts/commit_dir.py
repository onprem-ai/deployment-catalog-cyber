"""commit_dir.py LOCAL_DIR PROFILE_PATH MESSAGE [--delete-profile PATH]: write a card into the drafts catalog."""
import base64, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp
D = os.environ["DRAFTS_CATALOG_ID"]
src, prof, msg = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3]
writes = []
for root, dirs, files in os.walk(src):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in files:
        p = os.path.join(root, f); rel = os.path.relpath(p, src); data = open(p, "rb").read()
        try:
            writes.append({"path": prof + rel, "content": data.decode("utf-8")})
        except UnicodeDecodeError:
            raise SystemExit("binary file %s: push it through git" % rel)
dele = []
if "--delete-profile" in sys.argv:
    pre = sys.argv[sys.argv.index("--delete-profile") + 1].rstrip("/") + "/"
    dele = [e["path"] for e in cp.call("/api/v1/model-catalog/catalogs/files/list", model_catalog_id=D)["files"] if e["path"].startswith(pre)]
# remove files of this profile that are no longer in the local dir
existing = [e["path"] for e in cp.call("/api/v1/model-catalog/catalogs/files/list", model_catalog_id=D).get("files", []) if e["path"].startswith(prof)]
local = {w["path"] for w in writes}
dele += [p for p in existing if p not in local]
c = [c for c in cp.call("/api/v1/model-catalog/catalogs/list")["model_catalogs"] if c["model_catalog_id"] == D][0]
r = cp.call("/api/v1/model-catalog/catalogs/files/commit", {"model_catalog_id": D, "base_model_catalog_revision_id": c["current_model_catalog_revision_id"],
           "write_files": writes, "delete_paths": dele, "message": msg})
print("wrote %d, deleted %d, revision %s" % (len(writes), len(dele), (r.get("model_catalog_revision_id") or "")[:8]))
print([(p["deploy_profile_path"].split("/")[-1], p.get("problems") or "") for p in cp.call("/api/v1/model-catalog/deploy-profiles/list", model_catalog_id=D)["deploy_profiles"]])
