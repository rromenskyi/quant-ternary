import json,sys
def show(nodes,links):
    L={}
    for l in links:
        if isinstance(l,dict): L[l["id"]]=(l["origin_id"],l["origin_slot"])
        else: L[l[0]]=(l[1],l[2])
    for n in nodes:
        ins=["%s<-%s"%(i["name"],L.get(i.get("link"))) for i in n.get("inputs",[]) if i.get("link") is not None]
        print("   ",n["id"],n["type"][:28],"|",", ".join(ins),"|",json.dumps(n.get("widgets_values"))[:90])
D="/usr/local/lib/python3.12/dist-packages/comfyui_workflow_templates_json/templates/"
for t in sys.argv[1:]:
    d=json.load(open(D+t+".json")); print("==",t)
    for sg in d.get("definitions",{}).get("subgraphs",[]):
        if "Prompt Enh" in sg.get("name",""): continue
        print("  SG in:",[i["name"] for i in sg.get("inputs",[])], "out:",[o["name"] for o in sg.get("outputs",[])])
        show(sg["nodes"],sg["links"])
    print("  TOP"); show(d["nodes"],d["links"])
