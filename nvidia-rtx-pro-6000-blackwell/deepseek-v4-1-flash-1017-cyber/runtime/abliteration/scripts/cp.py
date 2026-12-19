"""Control plane API helpers for the scripts here.

CONTROL_PLANE_URL   the control plane's admin address, for example https://10.0.4.12:3443
CONTROL_PLANE_KEY_FILE  a file holding a control plane API key (scopes: the default plus
                    model-catalog:write for catalog changes); the key is never printed
INFERENCE_NODE_ID   the inference node to deploy on
DRAFTS_CATALOG_ID   the local catalog (no upstream) that holds the draft cards
"""
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request

CP = os.environ["CONTROL_PLANE_URL"].rstrip("/")
KEY = open(os.path.expanduser(os.environ["CONTROL_PLANE_KEY_FILE"])).read().strip()
NODE = os.environ.get("INFERENCE_NODE_ID", "")
CTX = ssl.create_default_context() if os.environ.get("CONTROL_PLANE_VERIFY_TLS", "1") == "1" else ssl._create_unverified_context()


def call(route, body=None, timeout=120, **q):
    url = CP + route + ("?" + urllib.parse.urlencode(q) if q else "")
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    try:
        raw = urllib.request.urlopen(req, timeout=timeout, context=CTX).read()
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %s %s: %s" % (e.code, route, e.read()[:800].decode(errors="replace")))
    return json.loads(raw) if raw else {}


def catalogs():
    return {c.get("name") or c["model_catalog_id"]: c for c in call("/api/v1/model-catalog/catalogs/list")["model_catalogs"]}
