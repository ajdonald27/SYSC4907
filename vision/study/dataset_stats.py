"""Box size (long side, pixels after resizing the image's long side to 640) per split."""
import glob, os, xml.etree.ElementTree as ET
import numpy as np
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
for split in ("train", "val", "test"):
    px, res = [], {}
    for f in glob.glob(f"{root}/{split}/xml/*.xml"):
        r = ET.parse(f).getroot()
        W, H = int(r.findtext("size/width")), int(r.findtext("size/height"))
        res[(W, H)] = res.get((W, H), 0) + 1
        for b in r.iter("bndbox"):
            w = float(b.findtext("xmax")) - float(b.findtext("xmin"))
            h = float(b.findtext("ymax")) - float(b.findtext("ymin"))
            px.append(max(w, h) * 640 / max(W, H))
    p = np.array(px)
    print(split, "boxes", len(p), "px@640 p10/25/50/75/90", np.percentile(p, [10, 25, 50, 75, 90]).round(1),
          "| <16px %.0f%%, 16-32 %.0f%%, 32-96 %.0f%%, >96 %.0f%%" % tuple(100 * np.histogram(p, [0, 16, 32, 96, 1e9])[0] / len(p)),
          "| top sizes", sorted(res.items(), key=lambda kv: -kv[1])[:3])
