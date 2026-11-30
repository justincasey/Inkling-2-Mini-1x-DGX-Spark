import json, collections
L=["en","de","pl","zh"]; V=201024; SL=128
build={l:json.load(open(f"/home/spark/hotvocab/{l}.build.ids.json")) for l in L}
held={l:json.load(open(f"/home/spark/hotvocab/{l}.held.ids.json")) for l in L}
w=collections.defaultdict(float)
for l in L:
    n=len(build[l])
    for t in build[l]: w[t]+=1.0/n
def cov(ranges, ids):
    return sum(1 for t in ids if any(lo<=t<hi for lo,hi in ranges))/len(ids)
rows=[]
for size in (32768,65536,98304,131072):
    nst=size//SL//4
    cand=[]
    for base in range(0, V-nst*SL+1, SL):
        lo,hi=base,base+nst*SL
        cand.append((sum(w.get(t,0.0) for t in range(lo,hi)),lo,hi))
    cand.sort(reverse=True)
    sel=[]; used=[]
    for s,lo,hi in cand:
        if any(not(hi<=a or lo>=b) for a,b in used): continue
        sel.append((lo,hi)); used.append((lo,hi))
        if len(sel)==4: break
    sel.sort()
    rows.append((size,sel,[cov(sel,held[l]) for l in L],[cov(sel,build[l]) for l in L]))
hdr="size  ranges                                              held en/de/pl/zh        build"
print(hdr)
for size,sel,h,b in rows:
    print(f"{size//1024:4d}K {sel} " + " ".join(f"{x:.3f}" for x in h) + "  " + " ".join(f"{x:.3f}" for x in b))
    open(f"/home/spark/hotvocab/ranges-{size//1024}k.txt","w").write("\n".join(f"{lo} {hi}" for lo,hi in sel)+"\n")
print("wrote ranges-{32,64,96,128}k.txt")
