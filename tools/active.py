import struct, sys, re, collections
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rd(f, fmt):
    s = struct.calcsize('<'+fmt); return struct.unpack('<'+fmt, f.read(s))[0]
def rstr(f):
    n = rd(f,'Q'); return f.read(n)
def skipval(f, t):
    if t == 8: rstr(f); return
    if t == 9:
        et = rd(f,'I'); n = rd(f,'Q')
        if et in T: f.seek(n*struct.calcsize(T[et]),1)
        else:
            for _ in range(n): skipval(f, et)
        return
    f.seek(struct.calcsize(T[t]),1)
import os
p = sys.argv[1]; f = open(p,'rb'); assert f.read(4)==b'GGUF'
ver=rd(f,'I'); nt=rd(f,'Q'); nk=rd(f,'Q')
for _ in range(nk):
    rstr(f); t=rd(f,'I'); skipval(f,t)
tl=[]
for _ in range(nt):
    name=rstr(f).decode(); nd=rd(f,'I'); dims=[rd(f,'Q') for _ in range(nd)]; ty=rd(f,'I'); off=rd(f,'Q')
    tl.append([name,dims,ty,off])
hdr_end=f.tell(); fsize=os.path.getsize(p)
data_start=(hdr_end+31)//32*32
tl.sort(key=lambda x:x[3])
for i,t in enumerate(tl):
    nxt = tl[i+1][3] if i+1<len(tl) else fsize-data_start
    t.append(nxt-t[3])
cat=collections.Counter(); par=collections.Counter()
for name,dims,ty,off,sz in tl:
    n=1
    for d in dims: n*=d
    m=re.match(r'blk\.(\d+)\.(.*)',name)
    if m:
        L=int(m.group(1)); s=m.group(2)
        if L==40: c='mtp_exps' if '_exps' in s else 'mtp_dense'
        elif '_exps' in s: c='trunk_exps'
        elif s.startswith('ple_'): c='trunk_ple_dense'
        else: c='trunk_dense'
    elif name=='output.weight': c='output_head'
    elif name=='token_embd.weight': c='token_embd'
    else: c='global_other'
    cat[c]+=sz; par[c]+=n
G=1e9
for c in cat: print(f"{c:18s} {cat[c]/G:8.3f} GB  {par[c]/1e9:7.3f} B params  {cat[c]*8/par[c]:.2f} bpw")
print("total", sum(cat.values())/G)
act = cat['trunk_dense']+cat['trunk_ple_dense']+cat['global_other']+cat['output_head']+cat['trunk_exps']*8/256
print(f"active bytes/token (trunk, 8/256 experts, full output head): {act/G:.3f} GB")
print(f"  of which experts {cat['trunk_exps']*8/256/G:.3f}, dense {(cat['trunk_dense']+cat['trunk_ple_dense']+cat['global_other'])/G:.3f}, head {cat['output_head']/G:.3f}")
mtp = cat['mtp_dense']+cat['mtp_exps']*8/256
print(f"mtp block per draft: {mtp/G:.3f} GB (+ head {cat['output_head']/G:.3f} unless shortlist)")
ap = par['trunk_dense']+par['trunk_ple_dense']+par['global_other']+par['output_head']+par['trunk_exps']*8/256
print(f"active params/token: {ap/1e9:.3f} B -> {2*ap/1e9:.2f} GFLOP")
