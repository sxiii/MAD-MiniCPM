import struct, sys, json, collections
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
GT = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
def rd(f, fmt):
    s = struct.calcsize('<'+fmt); return struct.unpack('<'+fmt, f.read(s))[0]
def rstr(f):
    n = rd(f,'Q'); return f.read(n).decode('utf-8','replace')
def rval(f, t):
    if t == 8: return rstr(f)
    if t == 9:
        et = rd(f,'I'); n = rd(f,'Q')
        if et in T and n > 64:
            sz = struct.calcsize(T[et]); first = [struct.unpack('<'+T[et], f.read(sz))[0] for _ in range(8)]
            f.seek((n-8)*sz, 1); return f"<array {T[et]} x{n} first={first}>"
        vals = [rval(f, et) for _ in range(n)]
        if n > 64: return f"<array x{n} first={vals[:5]}>"
        return vals
    return rd(f, T[t])
def main(p, tensors):
    f = open(p,'rb')
    assert f.read(4) == b'GGUF'
    ver = rd(f,'I'); nt = rd(f,'Q'); nk = rd(f,'Q')
    print(f"# {p}\nversion={ver} tensors={nt} kv={nk}")
    for _ in range(nk):
        k = rstr(f); t = rd(f,'I'); v = rval(f,t)
        s = repr(v)
        if len(s) > 300: s = s[:300]+'...'
        print(f"{k} = {s}")
    if tensors:
        tl = []
        for _ in range(nt):
            name = rstr(f); nd = rd(f,'I'); dims = [rd(f,'Q') for _ in range(nd)]; ty = rd(f,'I'); off = rd(f,'Q')
            tl.append((name,dims,GT.get(ty,ty)))
        c = collections.Counter(t[2] for t in tl)
        print("types:", dict(c))
        import re
        seen = {}
        for name,dims,ty in tl:
            key = re.sub(r'\.\d+\.', '.N.', name)
            if key not in seen:
                seen[key] = 0; print(f"  {name} {dims} {ty}")
            seen[key]+=1
        print("pattern counts:", {k:v for k,v in seen.items() if v>1 and v not in ()} if len(seen)<80 else len(seen))
main(sys.argv[1], len(sys.argv)>2)
