"""Probe COLUMNSTATISTICS and measure discovery options."""
from dotenv import load_dotenv
load_dotenv()
import requests, json, time
from src.connectors.powerbi import PowerBIConnector

c = PowerBIConnector()
token = c._get_access_token()
h = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
base = "https://api.powerbi.com/v1.0/myorg"
did = c.dataset_id


def dax(query):
    r = requests.post(f"{base}/datasets/{did}/executeQueries", headers=h,
        json={"queries": [{"query": query}], "serializerSettings": {"includeNulls": True}}, timeout=60)
    if r.ok:
        return r.json()["results"][0]["tables"][0].get("rows", [])
    print(f"  DAX error for: {query[:60]}... → {r.text[:300]}")
    return None


# Full COLUMNSTATISTICS — tables + columns
print("=== COLUMNSTATISTICS ===")
rows = dax("EVALUATE COLUMNSTATISTICS()")
if rows:
    tables = {}
    for row in rows:
        t = row["[Table Name]"]
        tables.setdefault(t, []).append(row)
    for tname, cols in tables.items():
        print(f"\nTable: {tname}  ({len(cols)} cols)")
        for c2 in cols:
            print(f"  {c2['[Column Name]']:30s}  min={str(c2['[Min]'])[:20]:22s}  max={str(c2['[Max]'])[:20]:22s}  card={c2['[Cardinality]']}")

# Try scanner for measures + relationships
print("\n\n=== SCANNER API ===")
scan_body = {"workspaces": [{"id": "00000000-0000-0000-0000-000000000000"}]}  # placeholder

# First, try admin/datasets to find the workspace
r = requests.get(f"{base}/admin/datasets/{did}", headers=h, timeout=30)
print("Admin dataset:", r.status_code, r.text[:300])

# Try XMLA endpoint via TMSCHEMA with executeQueries (some tenants support it)
print("\n\n=== RELATIONSHIPS via DAX ===")
rows2 = dax("EVALUATE SELECTCOLUMNS(INFO.RELATIONSHIPS(), \"From\", [FromTableID], \"To\", [ToTableID])")
print("INFO.RELATIONSHIPS:", rows2)

from dotenv import load_dotenv
load_dotenv()
import requests, json, time
from src.connectors.powerbi import PowerBIConnector

c = PowerBIConnector()
token = c._get_access_token()
h = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
base = "https://api.powerbi.com/v1.0/myorg"
did = c.dataset_id


def get(label, url):
    r = requests.get(url, headers=h, timeout=30)
    print(f"\n[{label}] {r.status_code}")
    print(r.text[:600])
    return r

def post(label, url, body):
    r = requests.post(url, headers=h, json=body, timeout=60)
    print(f"\n[{label}] {r.status_code}")
    print(r.text[:600])
    return r

def dax(label, query):
    return post(label, f"{base}/datasets/{did}/executeQueries",
        {"queries": [{"query": query}], "serializerSettings": {"includeNulls": True}})

# 1. Admin dataset metadata
get("Admin dataset meta", f"{base}/admin/datasets/{did}")

# 2. Get "My workspace" ID via admin API
r = get("Admin workspaces (personal)", f"{base}/admin/workspaces?$filter=type eq 'PersonalGroup'&$top=10")

# 3. Try scanner API - find all workspaces containing our dataset  
r = get("Admin datasets (find workspace)", f"{base}/admin/datasets/{did}/datasources")

# 4. DAX: try COLUMNSTATISTICS
dax("COLUMNSTATISTICS", "EVALUATE COLUMNSTATISTICS()")

# 5. Try __TABLES system table approach
dax("__TABLES", "EVALUATE __TABLES")

# 6. Try getting all user's workspaces to find "My workspace" ID
r = get("My workspaces", f"{base}/groups?$top=50")
if r.ok:
    ws = r.json().get("value", [])
    print(f"  Found {len(ws)} workspaces")
    for w in ws[:5]:
        print(f"    {w.get('id')} | {w.get('name')} | {w.get('type')}")
