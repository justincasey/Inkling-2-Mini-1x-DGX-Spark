import json, collections
L=["en","de","pl","zh"]
build={l:json.load(open(f"/home/spark/hotvocab/{l}.build.ids.json")) for l in L}
held={l:json.load(open(f"/home/spark/hotvocab/{l}.held.ids.json")) for l in L}
w=collections.defaultdict(float)
for l in L:
    n=len(build[l])
    for t in build[l]: w[t]+=1.0/n
rank=[t for t,_ in sorted(w.items(), key=lambda x:-x[1])]
print("free-form list (the top N tokens by frequency), held-out out-of-list rate per language:")
for size in (32768,65536,98304,131072):
    sel=set(rank[:size])
    print(f"{size//1024:4d}K " + " ".join(f"{l} {1-sum(1 for t in held[l] if t in sel)/len(held[l]):.4f}" for l in L))
print()
print("distinct tokens seen in the build halves:", len(rank), "of", 201024)
print("the 4-range lists above cover these ids per range; a free-form list is not expressible through vocab_strips (<=4 ranges)")
