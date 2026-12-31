"""Researcher's own chart. Never modifies an input. Uses the frozen engine, no parameter overrides."""
from pathlib import Path
import csv, ctypes, hashlib, json, os, sys, tempfile, uuid
import numpy as np
from PIL import Image
from engine34 import rv, run, fields, check, register, digest

HERE = Path(__file__).resolve().parent
HISTORY = "5b6f4f210ff5edc3344e1ad69d6cfb9321cf7289ebb01c7c6fb4efb8772b37a4"
LEGACY = "surface-repair/review-1"
SCHEMA = "surface-repair/review-2"
LABEL = "PROPOSED_SURFACE_PENDING_VALIDATION"
STATUS = "Proposed surface — pending validation"
WARNING = ("Experimental proposal. Check native slices, source registration, exclusions and "
           "neighboring sheets. Do not merge automatically. No sheet or text was verified.")
COLUMNS = ["row", "column", "x", "y", "z", "review_required"]


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, item):
    p.write_text(json.dumps(item, allow_nan=False, sort_keys=True, indent=2)+"\n", encoding="utf-8")


def catalogue():
    p = HERE/"history.json"
    check(rv.digest(p) == HISTORY, "The reference index changed. Extract a fresh kit.")
    return load(p)


def unused(out, inputs):
    check(not out.is_symlink() and not out.exists(), "Output already exists. Choose a new --out directory.")
    target = out.resolve()
    for folder in inputs:
        if folder is not None:
            path = folder.resolve()
            check(not target.is_relative_to(path) and not path.is_relative_to(target),
                  "Use a new output directory separate from every input and cache.")


def commit_new(src, dst):
    """Publish a complete sibling directory atomically. Never displace an existing destination."""
    check(sys.platform.startswith("linux"), "This export requires Linux for atomic no-replace publication.")
    libc = ctypes.CDLL(None, use_errno=True)
    check(hasattr(libc, "renameat2"), "System lacks atomic no-replace rename support.")
    rename = libc.renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(src), -100, os.fsencode(dst), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, "Cannot publish new review folder. "+os.strerror(error), dst)


def validate_channel(file, shape=None, coord=False):
    check(file.is_file() and not file.is_symlink(), "Missing or linked input channel "+file.name)
    with Image.open(file) as im:
        check(im.format=="TIFF" and im.n_frames==1 and len(im.getbands())==1,
              "Use a single-plane, single-channel TIFF for "+file.name)
        check(im.size[0]*im.size[1]<=2_000_000 and min(im.size)>0, "Grid exceeds the supported size.")
        check(not coord or im.mode=="F", "Expected float32 coordinates in "+file.name)
        check(im.getexif().get(274,1)==1, "Unexpected TIFF orientation in "+file.name)
        check(shape is None or im.size[::-1]==shape, "Grid dimensions differ in "+file.name)
        return im.size[::-1]


def read_inputs(chart, blocked):
    check(chart.is_dir(), "Use the tifxyz directory containing meta.json and x/y/z.tif.")
    meta_path = chart/"meta.json"
    check(meta_path.is_file() and not meta_path.is_symlink(), "Missing or linked meta.json.")
    meta = load(meta_path)
    check(isinstance(meta,dict) and meta.get("format","tifxyz")=="tifxyz"
          and meta.get("type","seg")=="seg" and "scale" in meta, "Expected tifxyz segmentation metadata.")
    check(not meta.get("review_required",False) and not ("validation_status" in meta or "status_label" in meta or
          "surface_repair_method" in meta or str(meta.get("name","")).startswith(("HUMAN_REVIEW_ONLY_",LABEL+"_"))), "Do not feed an unapproved proposal back into the estimator.")
    mask_names = [v.name for v in chart.iterdir() if "mask" in v.name.lower() or
                  v.stem.lower() in ("valid","invalid","exclude","excluded","blocked","filled_for_review")]
    names = json.dumps(meta.get("channels",[])).lower()
    check(not mask_names and not any(v in names for v in ("mask","valid","blocked","exclusion","excluded")),
          "Unresolved mask channel. Inspect its meaning and resolve exclusions before using a chart.")
    shape = None
    for axis in "xyz":
        shape = validate_channel(chart/(axis+".tif"), shape, True)
    signature = rv.manifest(chart)
    matrix, meta = rv.read_chart(chart)
    check(np.isfinite(matrix).all(), "Nonfinite coordinates. Use a clean native source.")
    check(rv.manifest(chart)==signature, "Source changed during read.")
    exclusion_hash = ""
    if blocked is None:
        excluded = np.zeros(shape, bool)
    else:
        validate_channel(blocked, shape)
        exclusion_hash = rv.digest(blocked)
        raw = rv.read_array(blocked)
        check(raw.shape == shape and np.isfinite(raw).all(), "Invalid or nonfinite exclusion grid.")
        excluded = raw != 0
    return matrix, meta, excluded, signature, exclusion_hash


def grid_key(signature):
    values = "".join(signature[c+".tif"] for c in "xyz")
    return hashlib.sha256(values.encode()).hexdigest()


def check_source(chart, blocked, sig, mask_hash):
    check(rv.manifest(chart)==sig, "Source coordinates or metadata changed during review.")
    check((rv.digest(blocked) if blocked else "")==mask_hash, "Exclusion mask changed during review.")
    check(not any("mask" in v.name.lower() for v in chart.iterdir()), "A source mask appeared during review.")


def inspect_history(s, origin, sig, index, g, m):
    source = grid_key(sig)
    check(index["sources"].get(source,s)==s, "The selected scan conflicts with this recorded chart.")
    identity = "|".join([source,*map(str,origin)])
    seed,mask = digest(g),digest(m)
    known = index["real"].get(identity)
    if known is None:
        # Preserve warnings on a renamed or re-encoded copy with the same local geometry.
        known = next((r for r in index["real"].values() if r["seed"]==seed and r["mask"]==mask),None)
    if known is not None:
        check(known["s"]==s and known["mask"]==mask and known["seed"]==seed,
              "These local inputs conflict with the recorded scan or gap.")
    return known, seed+"_"+mask in index["control"]


def check_component(a, block, pos, flag):
    found = False
    for d,sl in rv.whole.components(a,block):
        if [d["row"],d["column"]]!=pos:
            continue
        check(not found and not d["skip"] and d["n"]==int(flag.sum()), "Component or exclusion mismatch.")
        y,x = pos
        end_y,end_x = y+d["height"],x+d["width"]
        check(min(y,x,len(a)-end_y,a.shape[1]-end_x)>=3, "Incomplete three-ring border.")
        rim = np.s_[y-3:end_y+3,x-3:end_x+3]
        check(not block[rim].any() and np.array_equal(~rv.whole.positive(a[rim]),flag[rim])
              and flag[rim].sum()==flag.sum(), "Flagged positions must match the isolated source gap.")
        check(np.all(a[flag]==-1), "Only explicit (-1, -1, -1) holes are eligible for local export.")
        found = True
    check(found,"The selected source gap is missing.")


def check_files(source, block, out, rec):
    """Independent on-disk geometry, flag and table checks. No CT or solver required."""
    n = rec["exported"]
    check(rec["grid_shape"]==list(block.shape) and rec["serialization_verified"]is True
          and rec["kind"]=="local" and rec["warning"]==WARNING,"Review information changed.")
    check(rec["domain"]==("small" if n<=91 else "large"),"Wrong estimator domain.")
    check(uuid.UUID(rec["candidate_uuid"]).version==4, "Expected a unique review identity.")
    legacy = rec.get("schema")==LEGACY
    check(rec.get("schema") in (LEGACY,SCHEMA) and rec.get("review_required") is True and rec["accepted"]==0,
          "Invalid review receipt.")
    check(rec["state"]=="preview" and not rec["hold"] and isinstance(n,int) and 12<=n<=146 and n==rec["n"],
          "This receipt does not describe a cleared export.")
    check(rec["selected"]==("R33" if n<=91 else "R26B"),"Wrong estimator for size.")
    check(rec.get("control_geometry") is False, "A control has no review export.")
    sub = out/"candidate.tifxyz"
    required = [out/"filled_for_review.tif",out/"filled.csv",out/"review.html",out/"REVIEW_ONLY.txt"]
    required += [sub/f for f in ("x.tif","y.tif","z.tif","meta.json")]
    if rec["caution"]:
        required.append(out/"CHECK_LAYER.txt")
    check(not sub.is_symlink() and all(p.is_file()and not p.is_symlink()for p in required),
          "Incomplete or linked review files.")
    check(rv.manifest(sub)==rec["output"] and rv.digest(required[0])==rec["mask_sha256"]
          and rv.digest(required[1])==rec["table_sha256"], "Coordinate, mask or CSV checksum mismatch.")
    for p in required[2:4]+([out/"CHECK_LAYER.txt"]if rec["caution"]else[]):
        check(rv.digest(p)==rec["notes"][p.name], "Changed review file "+p.name)
    candidate,meta = rv.read_chart(sub)
    check(candidate.shape==source.shape and candidate.dtype==source.dtype, "Changed grid dimensions or type.")
    if legacy:
        label = "HUMAN_REVIEW_ONLY"
        check(all(k not in doc for doc in (rec,meta) for k in ("validation_status","status_label")),
              "Mixed proposal schema versions.")
    else:
        label = LABEL
        check(all(doc.get("validation_status")=="pending" and doc.get("status_label")==STATUS
                  for doc in (rec,meta)), "Expected pending validation in the receipt and surface metadata.")
    check(meta["uuid"]==rec["candidate_uuid"]and meta["review_required"]is True
          and meta["name"].startswith(label+"_") and meta["scale"]==rec["scale"],
          "Metadata mismatch. This must be a distinct unapproved surface.")
    check(meta["review_warning"]==(rec["caution"]or WARNING)
          and meta["surface_repair_method"]==rec["selected"],"Review label or warning changed.")
    check(set(p.name for p in sub.iterdir())=={"x.tif","y.tif","z.tif","meta.json"},"Unrecognized candidate channels.")
    check(meta.get("source_sha256")==grid_key(rec["chart"]), "The candidate describes a different source.")
    raw = rv.read_array(required[0])
    check(raw.shape==block.shape and raw.dtype==np.uint8 and np.isin(raw,[0,255]).all(),"Invalid review mask.")
    flag = raw==255
    check(int(flag.sum())==n and not (block&flag).any() and not (rv.whole.positive(source)&flag).any(),
          "Invalid count or protected coordinate.")
    check_component(source,block,rec["origin"],flag)
    known=rv.whole.positive(source)
    check(rec["known"]==int(known.sum()) and rec["unchanged"]==int(source.shape[0]*source.shape[1]-n),
          "Receipt counts disagree with source.")
    check(rv.samebits(source[~flag],candidate[~flag]) and
          np.array_equal(rv.whole.positive(candidate),known|flag),
          "Changed positions outside the mask, or a missing proposal.")
    check(digest(candidate[flag])==rec["coordinates_f32"],"Stored coordinates differ from the prediction.")
    scan=catalogue()["scans"][rec["scroll"]]
    check(rec["acquisition"]==scan["acq"] and (candidate[flag][:,::-1]<scan["shape"]).all(),
          "Output outside declared volume.")
    with required[1].open(newline="")as fp:
        tab = csv.reader(fp)
        check(next(tab,None)==COLUMNS,"Invalid review table header.")
        for r,c in np.argwhere(flag):
            line=next(tab,None)
            check(line is not None and len(line)==6 and line[:2]==[str(r),str(c)] and line[5]=="1" and
                  np.array_equal(np.array(line[2:5],dtype=float),candidate[r,c]),"Review table does not match the surface.")
        check(next(tab,None) is None,"Unexpected extra review row.")
    return dict(verified=True,selected=rec["selected"],positions=n,known=rec["known"],unchanged=rec["unchanged"],
                accepted=0,review_required=True,validation_status="pending",status_label=STATUS,
                check="Serialized geometry and flags verified. The tracing still needs validation.")


def verify_output(chart, dst, blocked=None):
    a, meta, excluded, hashes, h = read_inputs(chart,blocked)
    check(not dst.is_symlink() and not (dst/"review.json").is_symlink(),"Use the original review directory and receipt.")
    r = load(dst/"review.json")
    check(hashes==r["chart"] and h==r["blocked_sha256"], "Use the original chart and matching --blocked mask.")
    check(meta["scale"]==r["scale"] and meta.get("uuid")!=r["candidate_uuid"],"Source identity mismatch.")
    registry=catalogue()
    match_frame(registry,r["scroll"],hashes,meta,r["acquisition"])
    prior=registry["real"].get("|".join([grid_key(hashes),*map(str,r["origin"])]))
    if prior:
        check(prior["id"]==r["known_case"] and prior["review"] and prior["caution"]==r["caution"]
              and prior["xyz"]==r["coordinates_f32"], "Historical review restrictions have changed.")
    summary=check_files(a,excluded,dst,r)
    check_source(chart,blocked,hashes,h)
    return summary


def write_proposal(folder, rec, a, meta, block, sl, b, method, ctroot, mroot):
    import inspection
    g, m, proposal = b["bending"], b["mask"], b[method]
    ct,_ = fields(g,ctroot,mroot)
    q,flag = rv.verify_candidate(a,sl,g,m,proposal,ct,block,ct.shape)
    check(not rv.support.evidence(ct,q[flag].astype("f8"))[0].any(), "Weak rounded CT support.")
    check_component(a,block,rec["origin"],flag)
    check(rv.samebits(q[flag],proposal[m].astype("f4")) and digest(q[flag])==rec["coordinates_f32"],
          "Frozen coordinates changed.")
    receipt = rv.package(folder,a,meta,q,flag,block)
    path = folder/"candidate.tifxyz"/"meta.json"
    data = load(path)
    y,x=rec["origin"]
    data.update(review_required=True, validation_status="pending", status_label=STATUS, name=f"{LABEL}_{rec['selected']}_{rec['scroll']}_{y}_{x}",
                source_sha256=grid_key(rec["chart"]), surface_repair_method=rec["selected"],
                review_warning=rec["caution"]or WARNING)
    check(data["uuid"]!=meta.get("uuid") and uuid.UUID(data["uuid"]).version==4, "Expected a new chart UUID.")
    save(path,data)
    receipt["output"]=rv.manifest(path.parent)
    rec.update(receipt)
    rec.update(validation_status="pending",status_label=STATUS,exported=int(flag.sum()),candidate_uuid=data["uuid"],known=int(rv.whole.positive(a).sum()),
               unchanged=int((~flag).sum()),files=["candidate.tifxyz","filled_for_review.tif","filled.csv","review.html"])
    names=["REVIEW_ONLY.txt","review.html"]
    if rec["caution"]:
        (folder/"CHECK_LAYER.txt").write_text(rec["caution"]+"\n"+WARNING+"\n")
        names.append("CHECK_LAYER.txt")
    (folder/"REVIEW_ONLY.txt").write_text(
        f"{STATUS} · PHerc. {rec['scroll']} · {rec['selected']} · {rec['exported']} proposed points\n"
        + WARNING+"\n"+(rec["caution"]+"\n"if rec["caution"]else"")
        + "Automated inspection is possible. Keep unapproved coordinates separate from reference data.\n"
        + "Open review.html locally. For VC3D import only candidate.tifxyz as a separate pending surface.\n"
        + "Nonzero pixels (255) in filled_for_review.tif and the zero-based rows in filled.csv mark all additions.\n"
        + "The candidate contains XYZ geometry only. Auxiliary channels, approval and annotations do not transfer.\n"
        + "Do not use it as a replacement original. Keep the whole review folder together.\n")
    rec["images"]=inspection.build(folder/"review.html",q[sl].astype("f8"),m,ct,rec)
    rec["notes"]={key:rv.digest(folder/key) for key in names}
    rec["serialization_verified"]=True
    check_files(a,block,folder,rec)


def local(chart, ctroot, mroot, dst, s, y, x, blocked=None, make_copy=False, example=None):
    check(__debug__,"Use ordinary Python without -O.")
    history = catalogue()
    check(s in history["scans"],"Supported scan IDs are 0814, 1203, 1447 and 0500P2.")
    check(min(x,y)>=0, "Use zero-based, nonnegative --row and --column from the chart listing.")
    inputs=[chart,ctroot,mroot,blocked]
    unused(dst,inputs)
    check(ctroot.resolve()!=mroot.resolve(), "CT and M7 require distinct native level-0 directories.")
    register(s,chart,ctroot,mroot,dst)
    a,meta,block,src,mask_hash=read_inputs(chart,blocked)
    acq,ch,mh,shape,_ = rv.prev.ACQUISITIONS[s]
    match_frame(history,s,src,meta,acq)
    # Input geometry is read-only. The original estimator, including all prerequisite checks,
    # computes one result before the program looks at any matching historical annotations.
    a.setflags(write=False)
    sl,b,raw=run(a,s,y,x,ctroot,mroot,block)
    small=raw["domain"]=="small"
    method,state,hold=(("candidate",raw["state"],raw["hold"]) if small else
                       ("previous",raw["base_state"],raw["base_hold"]))
    matched,control=inspect_history(s,[y,x],src,history,b["bending"],b["mask"])
    rec=dict(schema=SCHEMA,kind="local",example=example,scroll=s,origin=[y,x],acquisition=acq,
             grid_shape=list(block.shape),scale=meta["scale"],chart=src,ct_header=ch,m7_header=mh,
             domain=raw["domain"],selected="R33" if small else "R26B",state=state,hold=hold,
             n=int(raw["n"]),blocked_sha256=mask_hash,exported=0,accepted=0,review_required=True,
             caution=matched["caution"] if matched else "",known_case=matched["id"] if matched else "",
             control_geometry=control,warning=WARNING,serialization_verified=False)
    if method in b:rec["coordinates_f32"]=digest(b[method][b["mask"]].astype("f4"))
    if state=="preview":
        check(method in b and not hold and rec["n"]==int(b["mask"].sum()),"Inconsistent preview status.")
        if make_copy:
            check(not control,"Recorded hidden-test geometry is ineligible for export.")
            if matched:
                check(matched["review"] and matched["frame"] and matched["state"]=="preview"
                      and rec["coordinates_f32"]==matched["xyz"],"Recorded review restrictions or coordinates differ. No copy.")
    if example:
        check(example!="H13" or rec.get("coordinates_f32")=="dc8eac99add8e6ac6b34064a5d3361a11631070d2c275a6ee21737612577bdf6",
              "Large example prediction differs.")
        if example!="H13":
            check(matched and matched["id"]==example and matched["state"]==state and matched["hold"]==hold
                  and rec.get("coordinates_f32","")==matched["xyz"],"Example disagrees with the original record.")
    # A held or unavailable proposal never produces predicted coordinates on disk.
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".surface-review-",dir=dst.parent)as tmp:
        folder=Path(tmp)/"payload";folder.mkdir()
        if state=="preview" and make_copy:
            write_proposal(folder,rec,a,meta,block,sl,b,method,ctroot,mroot)
        save(folder/"review.json",rec)
        check_source(chart,blocked,src,mask_hash)
        register(s,chart,ctroot,mroot,dst)
        unused(dst,inputs)
        commit_new(folder,dst)
    return rec


def plan(chart, blocked, s, y, x, ct=None, m7=None):
    """Offline inventory for a single site. Conservative box only, never an export decision."""
    from itertools import product
    from engine34 import control_limits,locate
    from review33 import field32
    hist=catalogue()
    check(s in hist["scans"] and min(y,x)>=0,"Select a known scan and an origin from the chart listing.")
    a,meta,block,src,mask_hash=read_inputs(chart,blocked)
    if s=='0500P2':
        check(rv.prev.ACQUISITIONS.setdefault(s,field32.P2)==field32.P2,"P2 mismatch")
    acq,ch,mh,shape,_=rv.prev.ACQUISITIONS[s]
    match_frame(hist,s,src,meta,acq)
    site=next((t for t,_ in rv.whole.components(a,block) if (t["row"],t["column"])==(y,x)),None)
    check(site is not None,"This bounding-box origin is absent from the listing.")
    check(not site["skip"],site["skip"])
    n=site["n"]
    check(12<=n<=146,"Unsupported gap size.")
    if n<92:
        sl,g,m=locate(a,y,x,block);boxes=[g]
    else:
        sl2,g2,m2=rv.select(a,y,x,block)
        sl=tuple(slice(z.start-1,z.stop+1)for z in sl2)
        check(all(0<=b.start and b.stop<=side for b,side in zip(sl,a.shape[:2])) and
              not block[sl].any(),"Missing or protected third ring.")
        g,m=rv.irr.initialize(a[sl])
        check(np.array_equal(np.pad(m2,1),m),"Incomplete third ring.")
        boxes=[g,g2]
    known,control=inspect_history(s,[y,x],src,hist,g,m)
    flag=np.zeros_like(block);flag[sl]=m
    check_component(a,block,[y,x],flag)
    for grid in boxes:control_limits(grid,s)
    low=np.floor(np.min([grid.min((0,1))for grid in boxes],axis=0)).astype(int)-88
    high=np.ceil(np.max([grid.max((0,1))for grid in boxes],axis=0)).astype(int)+89
    inventory={}
    for name,size,header,root in [("ct",128,ch,ct),("m7",192,mh,m7)]:
        chunks=["/".join(map(str,key))for key in product(*(
            range(start//size,(end-1)//size+1)for start,end in zip(low[::-1],high[::-1])))]
        entry=dict(header_sha256=header,chunk_size=size,box_files=len(chunks))
        if root is None:entry["relative_paths"]=chunks
        else:
            f=root/".zarray"
            entry["header_match"]=f.is_file() and rv.digest(f)==header
            entry["missing"]=[k for k in chunks if not (root/k).is_file()]
            entry["present"]=len(chunks)-len(entry["missing"])
        inventory[name]=entry
    check_source(chart,blocked,src,mask_hash)
    return dict(status="inventory only",scroll=s,acquisition=acq,origin=[y,x],positions=n,
                selected="R33" if n<92 else "R26B",xyz_begin=low.tolist(),xyz_end_exclusive=high.tolist(),
                level_zero_zyx=inventory,known_control=control,
                warning=known["caution"] if known else "",
                note="Conservative context box. Missing corners can fall outside the samples actually used. The estimator checks coverage where it samples. No prediction was made.")


def match_frame(history,s,src,meta,acq):
    check(history["sources"].get(grid_key(src),s)==s,"The recorded scan differs from --scroll.")
    check(acq==history["scans"][s]["acq"],"Registry mismatch.")
    for key in ("acquisition","volume_id"):
        if key in meta and str(meta[key]).isdigit() and len(str(meta[key]))==14:
            check(str(meta[key])==acq,"Declared volume disagrees with the selected acquisition.")
